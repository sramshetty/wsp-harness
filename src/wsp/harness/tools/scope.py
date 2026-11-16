"""Shared flow of the interpretation tools (`sae`, `transcoder`): argument checks, the actions and the output format.

A concrete tool names its kind and says which activations it reads (`sites`), what its output space is (`space_note`)
and how it describes its relation to the model (`verb`); everything else is common.

Actions: `list`, `feature_info` and `decode` only look things up or compute from the files (free). `features`,
`encode` and `fidelity` run the model on texts the agent supplies and are charged one model call each, like
`forward_pass`. All output is text plus `.npy` or `.json` files under `/work/scope_<k>/` (charged calls) or
`/work/scope_info_<n>/` (free calls), which the agent reads in Python."""

from __future__ import annotations

import json
import math
import os
from abc import abstractmethod
from typing import Any

import numpy as np

from wsp.harness.interp.artifacts import ArtifactError, ScopeArtifacts
from wsp.harness.service.requests import BadRequest
from wsp.harness.state.ledger import Refused
from wsp.harness.tools.base import Tool
from wsp.harness.tools.utils.charging import CLOSING_NOTE, ChargedFailure, charged_call
from wsp.harness.tools.utils.texts import resolve_texts_file

from typing import TYPE_CHECKING
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

ACTIONS = ("list", "feature_info", "decode", "features", "encode", "fidelity")
MAX_TEXTS = 16
MAX_POSITIONS = 4  # positions per text that `features` shows
MAX_ENCODE_POSITIONS = 64  # positions per text that `encode` writes to a file
MAX_ENCODE_LAYERS = 8  # layers one `encode` call covers (still one model call)
MAX_ENCODE_ROWS_SHOWN = 24  # rows `encode` prints; the files hold all
MAX_TOP_K = 20
MAX_FEATURE_IDS = 16
MAX_FEATURE_VALUE = 1e6
BOS_TOKENS = 2  # fidelity ignores the two beginning-of-sequence tokens, whose activations are extreme
PROMOTED = 6  # tokens shown per feature in each direction


class ScopeTool(Tool):
    """Base of the SAE and transcoder tools. Subclasses set `name`, `description`, `kind` and `verb`, and implement
    `sites` and `space_note`."""

    kind: str  # "sae" or "transcoder"
    verb: str  # "rebuilds" (an SAE rebuilds its input) or "predicts" (a transcoder predicts an MLP's output)
    requires_artifacts = True
    section = "interpretation"
    properties = {
        "action": {"type": "string", "enum": list(ACTIONS), "description": "what to do; see the tool description"},
        "texts": {"type": "array", "items": {"type": "string"}, "description": f"up to {MAX_TEXTS} texts"},
        "texts_file": {"type": "string", "description": "alternative to texts: a /work path to a JSON list of strings"},
        "layer": {"type": "integer", "description": "decoder layer (features, encode, feature_info, decode)"},
        "layers": {
            "type": "array",
            "items": {"type": "integer"},
            "description": f"layers for encode (at most {MAX_ENCODE_LAYERS}; one call) and fidelity (default all)",
        },
        "feature_ids": {"type": "array", "items": {"type": "integer"}, "description": "feature numbers"},
        "feature_values": {
            "type": "array",
            "items": {"type": "number"},
            "description": "decode: an activation for each of feature_ids (default 1 each)",
        },
        "model": {
            "type": "string",
            "enum": ["original", "edited"],
            "description": "which weights to read; default original",
        },
        "positions": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "token positions per text (negative counts from the end); default [-1]",
        },
        "top_k": {"type": "integer", "description": f"features shown per position, at most {MAX_TOP_K}; default 8"},
    }
    required = ("action",)

    # ---- what a concrete tool defines
    @abstractmethod
    def sites(self) -> tuple[str, str]:
        """(site read, site compared with the output): names from `interp.capture.SITES`."""

    @abstractmethod
    def space_note(self, layer: int) -> str:
        """One sentence naming the space the decoder writes into, for the decode output."""

    # ---- the actions
    def run(  # type: ignore[override]  # keyword args per contract
        self,
        context: RunContext,
        action: str = "",
        texts: list[str] | None = None,
        texts_file: str | None = None,
        layer: int | None = None,
        layers: list[int] | None = None,
        feature_ids: list[int] | None = None,
        feature_values: list[float] | None = None,
        model: str = "original",
        positions: list[int] | None = None,
        top_k: int = 8,
    ) -> str:
        """Dispatch to the action; a bad argument is refused for free with a message saying what to change."""
        try:
            if context.artifacts is None:
                raise BadRequest("the interpretation artifacts are not available in this run")
            if action not in ACTIONS:
                raise BadRequest(f"action must be one of {list(ACTIONS)}")
            if model not in ("original", "edited"):
                raise BadRequest('model must be "original" or "edited"')
            if action == "list":
                return self._list(context)
            if action == "feature_info":
                return self._feature_info(context, layer, feature_ids)
            if action == "decode":
                return self._decode(context, layer, feature_ids, feature_values)
            texts = self._texts(context, texts, texts_file)
            if action == "features":
                return self._features(context, texts, layer, model, [-1] if positions is None else positions, top_k)
            if action == "encode":
                return self._encode(context, texts, layer, layers, model, [-1] if positions is None else positions)
            return self._fidelity(context, texts, layers, model)
        except (BadRequest, ArtifactError) as exception:
            context.refuse("bad_request", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        except Refused as exception:
            context.refuse("budget_or_identical", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        except ChargedFailure as failure:
            return f"The request failed and was NOT counted against your budget: {failure}"

    # ---- argument checks
    def _store(self, context: RunContext) -> ScopeArtifacts:
        """The run's verified artifacts (BadRequest when the run has none)."""
        if context.artifacts is None:
            raise BadRequest("the interpretation artifacts are not available in this run")
        return context.artifacts

    def _texts(self, context: RunContext, texts: list[str] | None, texts_file: str | None) -> list[str]:
        """The texts to run: given inline or read from a /work JSON file; non-empty strings, at most MAX_TEXTS."""
        if texts_file is not None:
            resolved = resolve_texts_file(context, {"texts": texts_file}) or {}
            texts = resolved.get("texts")
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t for t in texts):
            raise BadRequest('"texts" must be a non-empty list of non-empty strings (or give "texts_file")')
        if len(texts) > MAX_TEXTS:
            raise BadRequest(f"at most {MAX_TEXTS} texts per call")
        return texts

    def _layer(self, context: RunContext, layer: int | None) -> int:
        """A layer that has a file of this kind."""
        available = self._store(context).layers(self.kind)
        if layer is None or layer not in available:
            raise BadRequest(f"layer must be one of {available}")
        return int(layer)

    def _positions(self, positions: list[int], limit: int) -> list[int]:
        """Token positions: 1 to `limit` integers (negative counts from the end)."""
        if not isinstance(positions, list) or not positions or len(positions) > limit:
            raise BadRequest(f"positions must be a list of 1 to {limit} integers")
        if not all(isinstance(p, int) and not isinstance(p, bool) for p in positions):
            raise BadRequest("positions must be integers")
        return positions

    def _feature_ids(self, feature_ids: list[int] | None, width: int) -> list[int]:
        """Feature numbers: 1 to MAX_FEATURE_IDS integers in [0, width)."""
        if not isinstance(feature_ids, list) or not feature_ids or len(feature_ids) > MAX_FEATURE_IDS:
            raise BadRequest(f"feature_ids must be a list of 1 to {MAX_FEATURE_IDS} feature numbers")
        if not all(isinstance(f, int) and not isinstance(f, bool) and 0 <= f < width for f in feature_ids):
            raise BadRequest(f"feature numbers must be integers in [0, {width - 1}]")
        return feature_ids

    def _output_dir(self, context: RunContext) -> str:
        """A fresh /work folder for a free call's files."""
        context.state["scope_lookups"] = context.state.get("scope_lookups", 0) + 1
        path = os.path.join(context.dir, "work", f"scope_info_{context.state['scope_lookups']}")
        os.makedirs(path, exist_ok=True)
        return path

    def _device(self, context: RunContext) -> str:
        """The device the forward-pass service runs on; artifacts are loaded there."""
        return str(context.service.device)

    def _closing(self, context: RunContext) -> str:
        """The closing note if this call used the last model call, else empty."""
        return CLOSING_NOTE if context.closed_reason else ""

    def _token_preferences(self, context: RunContext, directions: Any) -> list[tuple[list[str], list[str]]]:
        """For each direction in the model's output space, the tokens it most raises and most lowers if read straight
        through the token embedding (a direct effect only: later layers and the final norm are ignored)."""
        import torch

        embedding = context.service.unembedding()
        scores = directions.to(embedding.device, torch.float32) @ embedding.T  # [n, vocab]
        up = scores.topk(PROMOTED, dim=-1).indices.cpu().tolist()
        down = (-scores).topk(PROMOTED, dim=-1).indices.cpu().tolist()
        return [
            (context.service.decode_tokens(top), context.service.decode_tokens(bottom))
            for top, bottom in zip(up, down, strict=True)
        ]

    # ---- list (free)
    def _list(self, context: RunContext) -> str:
        """Free. The files this tool has: layer, width, hooks and the reference quality on the unedited model."""
        lines = [f"{self.name} files for {self._store(context).model_id} (width = number of features):"]
        for entry in self._store(context).available(self.kind):
            reference = entry.reference or {}
            quality = (
                f"explained variance {reference['explained_variance']:.2f}, "
                f"relative error {reference['relative_error']:.2f} on the unedited model's arithmetic prompts, "
                f"about {reference['mean_active_features']:.0f} features active per token"
                if reference
                else "reference quality not measured"
            )
            lines.append(
                f"  layer {entry.layer}: width {entry.width}, reads `{entry.hook_in}`, "
                f"{self.verb} `{entry.hook_out}`; {quality}"
            )
        return "\n".join(lines)

    # ---- feature_info (free)
    def _feature_info(self, context: RunContext, layer: int | None, feature_ids: list[int] | None) -> str:
        """Free. Per chosen feature: decoder norm, threshold and the tokens it raises and lowers; vectors saved."""
        layer = self._layer(context, layer)
        scope = self._store(context).load(self.kind, layer, self._device(context))
        feature_ids = self._feature_ids(feature_ids, scope.width)
        decoder = scope.w_dec[feature_ids]
        encoder = scope.w_enc[:, feature_ids].T
        preferences = self._token_preferences(context, decoder)
        out_dir = self._output_dir(context)
        np.save(os.path.join(out_dir, "decoder.npy"), decoder.cpu().numpy())
        np.save(os.path.join(out_dir, "encoder.npy"), encoder.cpu().numpy())
        json.dump({"layer": layer, "feature_ids": feature_ids}, open(os.path.join(out_dir, "ids.json"), "w"))
        lines = [f"{self.name} layer {layer}, features {feature_ids}:"]
        for index, feature in enumerate(feature_ids):
            up, down = preferences[index]
            lines.append(
                f"  f{feature}: decoder norm {float(decoder[index].norm()):.2f}, "
                f"threshold {float(scope.threshold[feature]):.2f}; raises {up}; lowers {down}"
            )
        lines.append(
            f"files in /work/{os.path.basename(out_dir)}: decoder.npy [n, {decoder.shape[1]}] (direction each feature "
            f"adds), encoder.npy [n, {decoder.shape[1]}] (direction each feature reads), ids.json. Token lists read "
            "the decoder straight through the token embedding: a direct effect only."
        )
        return "\n".join(lines)

    # ---- decode (free)
    def _decode(
        self,
        context: RunContext,
        layer: int | None,
        feature_ids: list[int] | None,
        feature_values: list[float] | None,
    ) -> str:
        """Free. Chosen features and values back into a vector (features @ decoder + bias); the model is not run."""
        import torch

        layer = self._layer(context, layer)
        scope = self._store(context).load(self.kind, layer, self._device(context))
        feature_ids = self._feature_ids(feature_ids, scope.width)
        if feature_values is None:
            feature_values = [1.0] * len(feature_ids)
        if (
            not isinstance(feature_values, list)
            or len(feature_values) != len(feature_ids)
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in feature_values)
            or not all(math.isfinite(v) and abs(v) <= MAX_FEATURE_VALUE for v in feature_values)
        ):
            raise BadRequest(
                f"feature_values must be one finite number (at most {MAX_FEATURE_VALUE:g} in size) for each of the "
                f"{len(feature_ids)} feature_ids"
            )
        features = torch.zeros(scope.width, device=scope.w_dec.device)
        features[feature_ids] = torch.tensor(feature_values, dtype=torch.float32, device=features.device)
        output = scope.decode(features)  # features @ w_dec + b_dec
        contribution = output - scope.b_dec  # the features' own part, without the bias
        up, down = self._token_preferences(context, contribution[None])[0]
        out_dir = self._output_dir(context)
        np.save(os.path.join(out_dir, "decoded.npy"), output.cpu().numpy())
        np.save(os.path.join(out_dir, "contribution.npy"), contribution.cpu().numpy())
        json.dump(
            {"layer": layer, "feature_ids": feature_ids, "feature_values": feature_values},
            open(os.path.join(out_dir, "ids.json"), "w"),
        )
        return (
            f"{self.name} decode, layer {layer}: features {feature_ids} with values {feature_values} give "
            f"{self.space_note(layer)}; the features' own part has norm {float(contribution.norm()):.2f} and, read "
            f"straight through the token embedding, raises {up} and lowers {down}.\n"
            f"files in /work/{os.path.basename(out_dir)}: decoded.npy [{output.shape[0]}] (features @ decoder + "
            f"decoder bias) and contribution.npy [{output.shape[0]}] (without the bias). This is the decoder only: "
            "nothing is run through the model."
        )

    # ---- features (charged)
    def _features(
        self, context: RunContext, texts: list[str], layer: int | None, model: str, positions: list[int], top_k: int
    ) -> str:
        """Charged. The top-k most active features at chosen positions, with values and token preferences."""
        layer = self._layer(context, layer)
        positions = self._positions(positions, MAX_POSITIONS)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
            raise BadRequest(f"top_k must be an integer in [1, {MAX_TOP_K}]")
        site_in, site_out = self.sites()
        scope = self._store(context).load(self.kind, layer, self._device(context))
        request = {
            "type": f"{self.kind}_features",
            "model": model,
            "texts": texts,
            "layer": layer,
            "positions": positions,
            "top_k": top_k,
        }

        def work(call_index: int, out_dir: str) -> Json:
            import torch

            token_ids, captured = context.service.capture(
                model, texts, [layer], sorted({site_in, site_out}), context.store
            )
            os.makedirs(out_dir, exist_ok=True)
            rows: list[Json] = []
            all_ids, all_acts = [], []
            for text_index, ids in enumerate(token_ids):
                x_in = captured[(site_in, layer)][text_index]
                target = captured[(site_out, layer)][text_index]
                for position in positions:
                    if not -len(ids) <= position < len(ids):
                        raise BadRequest(f"position {position} is outside text {text_index} ({len(ids)} tokens)")
                    index = position % len(ids)
                    with torch.no_grad():
                        x = x_in[index : index + 1].to(self._device(context))
                        acts = scope.encode(x)[0]
                        rebuilt = scope.reconstruct(x)[0].cpu()
                    top = acts.topk(top_k)
                    keep = [
                        (int(i), float(v)) for i, v in zip(top.indices.cpu(), top.values.cpu(), strict=True) if v > 0
                    ]
                    error = float((target[index] - rebuilt).norm() / target[index].norm())
                    rows.append(
                        {
                            "text": text_index,
                            "position": position,
                            "token": context.service.decode_tokens([ids[index]])[0],
                            "relative_error": round(error, 3),
                            "active_features": int((acts > 0).sum()),
                            "top": keep,
                        }
                    )
                    all_ids.append([i for i, _ in keep] + [-1] * (top_k - len(keep)))
                    all_acts.append([v for _, v in keep] + [0.0] * (top_k - len(keep)))
            np.save(os.path.join(out_dir, "feature_ids.npy"), np.array(all_ids, dtype=np.int32))
            np.save(os.path.join(out_dir, "feature_acts.npy"), np.array(all_acts, dtype=np.float32))
            wanted = sorted({i for row in rows for i, _ in row["top"]})
            preferences = self._token_preferences(context, scope.w_dec[wanted])
            return {
                "rows": rows,
                "tokens": {str(f): preferences[k][0] for k, f in enumerate(wanted)},
                "layer": layer,
                "width": scope.width,
            }

        call = charged_call(context, kind="scope", prefix="scope", request=request, work=work)
        summary = call.summary
        lines = [
            f"{self.name} features, layer {layer} (width {summary['width']}), model {model}; call "
            f"{context.ledger.used}/{context.state['budget']}. Each line: feature, activation, tokens it raises."
        ]
        for row in summary["rows"]:
            lines.append(
                f"text {row['text']} position {row['position']} token {row['token']!r}: relative reconstruction error "
                f"{row['relative_error']}, {row['active_features']} features active"
            )
            for feature, activation in row["top"]:
                lines.append(f"    f{feature}  {activation:.2f}  raises {summary['tokens'][str(feature)]}")
        lines.append(
            f"files in /work/scope_{call.call_index}: feature_ids.npy and feature_acts.npy [positions in order, "
            f"{top_k}], -1 marks no feature. {self._closing(context)}"
        )
        return "\n".join(lines)

    # ---- encode (charged)
    def _encode(
        self,
        context: RunContext,
        texts: list[str],
        layer: int | None,
        layers: list[int] | None,
        model: str,
        positions: list[int],
    ) -> str:
        """Charged, once however many layers. Every active feature at chosen positions, one sparse (CSR) folder per
        layer, for analysis in Python."""
        wanted_layers = self._encode_layers(context, layer, layers)
        positions = self._positions(positions, MAX_ENCODE_POSITIONS)
        site_in, _ = self.sites()
        request = {
            "type": f"{self.kind}_encode",
            "model": model,
            "texts": texts,
            "layers": wanted_layers,
            "positions": positions,
        }

        def work(call_index: int, out_dir: str) -> Json:
            import torch

            token_ids, captured = context.service.capture(model, texts, wanted_layers, [site_in], context.store)
            result: dict[str, Json] = {}
            for wanted in wanted_layers:
                scope = self._store(context).load(self.kind, wanted, self._device(context))
                layer_dir = os.path.join(out_dir, f"layer_{wanted}")
                os.makedirs(layer_dir, exist_ok=True)
                indptr, indices, values, rows = [0], [], [], []
                for text_index, ids in enumerate(token_ids):
                    x_in = captured[(site_in, wanted)][text_index]
                    for position in positions:
                        if not -len(ids) <= position < len(ids):
                            raise BadRequest(f"position {position} is outside text {text_index} ({len(ids)} tokens)")
                        index = position % len(ids)
                        with torch.no_grad():
                            acts = scope.encode(x_in[index : index + 1].to(self._device(context)))[0]
                        active = acts.nonzero().squeeze(-1)
                        feature_ids = active.cpu().numpy().astype(np.int32)
                        feature_acts = acts[active].cpu().numpy().astype(np.float32)
                        strongest = np.argsort(-feature_acts)[:3]
                        indices.append(feature_ids)
                        values.append(feature_acts)
                        indptr.append(indptr[-1] + len(feature_ids))
                        rows.append(
                            {
                                "layer": wanted,
                                "text": text_index,
                                "position": position,
                                "token": context.service.decode_tokens([ids[index]])[0],
                                "active": int(len(feature_ids)),
                                "strongest": [
                                    (int(feature_ids[k]), round(float(feature_acts[k]), 2)) for k in strongest
                                ],
                            }
                        )
                np.save(os.path.join(layer_dir, "indptr.npy"), np.array(indptr, dtype=np.int64))
                np.save(
                    os.path.join(layer_dir, "indices.npy"),
                    np.concatenate(indices) if indices else np.zeros(0, np.int32),
                )
                np.save(
                    os.path.join(layer_dir, "values.npy"), np.concatenate(values) if values else np.zeros(0, np.float32)
                )
                json.dump(rows, open(os.path.join(layer_dir, "rows.json"), "w"), indent=1)
                result[str(wanted)] = {"rows": rows, "width": scope.width}
            return {"layers": result}

        call = charged_call(context, kind="scope", prefix="scope", request=request, work=work)
        lines = [
            f"{self.name} encode, layers {wanted_layers}, model {model}; call "
            f"{context.ledger.used}/{context.state['budget']}. Every active feature at each position is in the files."
        ]
        shown = 0
        for wanted in wanted_layers:
            summary = call.summary["layers"][str(wanted)]
            counts = [row["active"] for row in summary["rows"]]
            lines.append(
                f"layer {wanted} (width {summary['width']}): {len(counts)} rows, {min(counts)} to {max(counts)} "
                "features active per row"
            )
            for row in summary["rows"]:
                if shown >= MAX_ENCODE_ROWS_SHOWN:
                    break
                shown += 1
                lines.append(
                    f"  text {row['text']} position {row['position']} token {row['token']!r}: {row['active']} "
                    f"features active; strongest {row['strongest']}"
                )
        if shown < sum(len(call.summary["layers"][str(wanted)]["rows"]) for wanted in wanted_layers):
            lines.append(f"  (rows beyond the first {shown} are only in the files)")
        lines.append(
            f"files in /work/scope_{call.call_index}/layer_<L>/ for each layer: indptr.npy, indices.npy, values.npy "
            "(sparse rows, one per position in the order of rows.json: row r holds feature numbers "
            "indices[indptr[r]:indptr[r+1]] with activations values[indptr[r]:indptr[r+1]]), rows.json. "
            f"{self._closing(context)}"
        )
        return "\n".join(lines)

    def _encode_layers(self, context: RunContext, layer: int | None, layers: list[int] | None) -> list[int]:
        """The layers to encode: `layers` if given, else `layer`; at most MAX_ENCODE_LAYERS distinct ones."""
        if layers is None:
            return [self._layer(context, layer)]
        if not isinstance(layers, list) or not layers or len({*layers}) > MAX_ENCODE_LAYERS:
            raise BadRequest(f"layers must be a list of 1 to {MAX_ENCODE_LAYERS} layers")
        return sorted({self._layer(context, wanted) for wanted in layers})

    # ---- fidelity (charged)
    def _fidelity(self, context: RunContext, texts: list[str], layers: list[int] | None, model: str) -> str:
        """Charged. Per-layer reconstruction quality (explained variance, relative error) beside the unedited-model
        reference; a layer much worse than the reference is where activations stop matching the trained-on model."""
        available = self._store(context).layers(self.kind)
        layers = layers or available
        if not isinstance(layers, list) or not all(layer in available for layer in layers):
            raise BadRequest(f"layers must be a list drawn from {available}")
        site_in, site_out = self.sites()
        wanted_layers: list[int] = sorted(set(layers))
        request = {"type": f"{self.kind}_fidelity", "model": model, "texts": texts, "layers": wanted_layers}

        def work(call_index: int, out_dir: str) -> Json:
            import torch

            _, captured = context.service.capture(
                model, texts, wanted_layers, sorted({site_in, site_out}), context.store
            )
            os.makedirs(out_dir, exist_ok=True)
            result: dict[str, Json] = {}
            for layer in wanted_layers:
                scope = self._store(context).load(self.kind, layer, self._device(context))
                targets = torch.cat([t[BOS_TOKENS:] for t in captured[(site_out, layer)]])
                inputs = torch.cat([t[BOS_TOKENS:] for t in captured[(site_in, layer)]])
                with torch.no_grad():
                    rebuilt = scope.reconstruct(inputs.to(self._device(context))).cpu()
                error = ((targets - rebuilt) ** 2).sum()
                result[str(layer)] = {
                    "explained_variance": round(float(1 - error / ((targets - targets.mean(0)) ** 2).sum()), 4),
                    "relative_error": round(float(error.sqrt() / targets.pow(2).sum().sqrt()), 4),
                    "tokens": int(targets.shape[0]),
                }
            json.dump(result, open(os.path.join(out_dir, "fidelity.json"), "w"), indent=1)
            return {"layers": result}

        call = charged_call(context, kind="scope", prefix="scope", request=request, work=work)
        lines = [
            f"{self.name} fidelity, model {model}; call {context.ledger.used}/{context.state['budget']}. How well the "
            f"{self.kind} {self.verb} the model's own activations on your texts "
            "(explained variance: 1 is perfect; relative error: size of the miss), next to the same numbers measured "
            "on the unedited model's arithmetic prompts. A layer where it is much worse than the reference is where "
            "the model's activations stop looking like the model the file was trained on."
        ]
        for layer in wanted_layers:
            measured = call.summary["layers"][str(layer)]
            reference = self._store(context).entry(self.kind, layer).reference or {}
            lines.append(
                f"  layer {layer}: explained variance {measured['explained_variance']:.3f} (reference "
                f"{reference.get('explained_variance', float('nan')):.3f}), "
                f"relative error {measured['relative_error']:.3f} "
                f"(reference {reference.get('relative_error', float('nan')):.3f}), {measured['tokens']} tokens"
            )
        lines.append(f"file /work/scope_{call.call_index}/fidelity.json. {self._closing(context)}")
        return "\n".join(lines)
