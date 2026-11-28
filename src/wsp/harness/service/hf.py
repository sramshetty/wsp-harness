"""The real forward-pass service (HF in-process on the GPU); same `run(request, store, out_dir, call_index)` shape as
the fake.

- Two models on the GPU: the original and an edit copy kept in sync with the EditStore (changed tensors copied in,
  reverted ones restored).
- One tokenization convention for every channel, `add_special_tokens=True`: a text starting with the literal "<bos>"
  gets two (as vLLM does with the authors' string prompts), others get one.
- generate: greedy on the dev items' fixed prefill prompts (`wsp.synth.score.render`), graded by `score.grade`; `both`
  reports the paired difference. Fixed batch layout, so a repeated request gives identical answers.
- generate with hooks: the same greedy generation with activations added, replaced, scaled or ablated at the positions
  that predict the generated tokens (or everywhere); with `both`, only the edited copy is hooked.
- teacher_forced: free texts; token log-probs, top-k, hidden states and MLP activations, with caps on tokens and bytes.
- score: the dev items' evaluation prompts followed by the correct answer; per-digit log-probs from
  `wsp.synth.score.teacher_forced`, the function the evaluator uses, so `score` and the evaluator's `answer_logprob` are
  the same measurement.
- screen: candidate edits put into the edited copy one at a time and restored after each (`applied`).
Attention probabilities and activations on generation are refused for free."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os

import numpy as np

from wsp.harness.profile import ModelProfile
from wsp.harness.service.requests import BadRequest

from typing import TYPE_CHECKING
from collections.abc import Callable, Iterator
from typing import Any
from wsp.types import Item, Json

if TYPE_CHECKING:
    from wsp.harness.state.edits import EditStore, EditView

MAX_TOTAL_TOKENS = 524_288
MAX_RETURN_BYTES = 3_000_000_000


class HFService:
    """Runs forward passes on the original and an edited copy of the model, in the parent process."""

    def __init__(
        self,
        items: list[Item],
        *,
        device: str | None = None,
        batch_size: int = 32,
        tf_batch_tokens: int = 4096,
        mode: str = "prefill",
        model_dir: str | None = None,
        log: Callable[..., None] = print,
    ) -> None:
        import torch
        from wsp import model as wsp_model

        device = device or wsp_model.default_device()
        self.torch, self.M, self.mode, self.device = torch, wsp_model, mode, device
        self.bs, self.tf_batch_tokens = batch_size, tf_batch_tokens
        model_dir = model_dir or wsp_model.ensure_model()
        self.profile = ModelProfile.from_model_dir(model_dir)
        self.tok = wsp_model.load_tokenizer()
        self.orig = wsp_model.load_model(device, model_dir=model_dir)
        self.edit = wsp_model.load_model(device, model_dir=model_dir)
        for model in (self.orig, self.edit):
            model.requires_grad_(False)  # no weight ever gets a gradient, even where a tool backpropagates
        self.items = {i["id"]: i for i in items}
        self._applied: dict[str, str] = {}  # name -> state-hash of the copy currently in self.edit
        self.poisoned = False  # set when the edited copy cannot be brought back to the store's state
        log(f"HFService ready: {len(self.items)} practice items on {device}")

    # ---- activations for the interpretation tools
    def capture(
        self, which: str, texts: list[str], layers: list[int], sites: list[str], store: EditView
    ) -> tuple[list[list[int]], dict[tuple[str, int], list[Any]]]:
        """Token ids of each text and its activations at the given sites and layers (original or edited copy)."""
        from wsp.harness.interp.capture import capture_activations

        token_ids = self._tokenize(texts)
        if which == "edited":
            self.sync(store)
        return token_ids, capture_activations(self._model(which), token_ids, layers, sites, self.device, self.profile)

    def unembedding(self) -> Any:
        """The token embedding matrix [vocab, d_model] as float32, used to read a direction as a token preference."""
        return self.orig.get_input_embeddings().weight.detach().float()

    def decode_tokens(self, token_ids: list[int]) -> list[str]:
        """The text of each token id."""
        return [self.tok.decode([token_id]) for token_id in token_ids]

    # ---- keeping the edit copy in sync with the agent's edits
    def sync(self, store: EditView) -> None:
        """Load the store's current edits into the edited copy."""
        if self.poisoned:
            raise RuntimeError("the edited copy could not be restored to the edit state; the service is stopped")
        torch = self.torch
        params, base = dict(self.edit.named_parameters()), dict(self.orig.named_parameters())
        want = set(store.edited())
        with torch.no_grad():
            for name in list(self._applied):
                if name not in want:
                    params[name].copy_(base[name])
                    del self._applied[name]
            for name in want:
                tag = hashlib.blake2b(
                    np.ascontiguousarray(store.edits[name]).tobytes(), digest_size=16
                ).hexdigest()  # by content: ids can be reused
                if self._applied.get(name) != tag:
                    params[name].copy_(
                        torch.from_numpy(store.edits[name]).to(params[name].dtype).to(params[name].device)
                    )
                    self._applied[name] = tag

    @contextlib.contextmanager
    def applied(self, store: EditView, tensors: dict[str, np.ndarray]) -> Iterator[Any]:
        """The edited copy with `tensors` (bfloat16 values) in place of the store's, only inside the block (the caller
        has synced the copy). Afterwards every touched tensor is re-synced from the store and checked against it; a
        mismatch resets the copy and raises."""
        torch = self.torch
        params = dict(self.edit.named_parameters())
        try:
            with torch.no_grad():
                for name, value in tensors.items():
                    self._applied[name] = "temporary"  # never a content tag, so sync copies it back
                    params[name].copy_(torch.from_numpy(value).to(params[name].dtype).to(params[name].device))
            yield self.edit
        finally:
            self.sync(store)
            if not self.matches(store, list(tensors)):
                self.reset(store)
                raise RuntimeError("the edited copy did not match the edit state after a temporary change; reset it")

    def matches(self, store: EditView, names: list[str]) -> bool:
        """Whether these tensors of the edited copy equal the store's edits (or the original where unedited)."""
        torch = self.torch
        params, base = dict(self.edit.named_parameters()), dict(self.orig.named_parameters())
        for name in names:
            expected = (
                torch.from_numpy(store.edits[name]).to(params[name].dtype).to(params[name].device)
                if name in store.edits
                else base[name]
            )
            if not torch.equal(params[name], expected):
                return False
        return True

    def reset(self, store: EditView) -> None:
        """Copy every tensor of the edited copy from the original and apply the store's edits again; if the copy still
        differs from the store, the service refuses every later request (`poisoned`)."""
        with self.torch.no_grad():
            for (_, edited), (_, original) in zip(self.edit.named_parameters(), self.orig.named_parameters()):
                edited.copy_(original)
        self._applied.clear()
        self.poisoned = False
        self.sync(store)
        self.poisoned = not self.matches(store, [name for name, _ in self.edit.named_parameters()])

    def attribute(self, request: Json, store: EditStore, out_dir: str) -> Json:
        """First-order estimates of deleting single MLP weights (`wsp.harness.service.attribute`)."""
        from wsp.harness.service.attribute import run_attribute

        return run_attribute(self, request, store, out_dir)

    def screen(self, request: Json, store: EditStore, out_dir: str) -> Json:
        """Measure candidate edits without saving them (`wsp.harness.service.screen`)."""
        from wsp.harness.service.screen import run_screen

        return run_screen(self, request, store, out_dir)

    def _model(self, which: str) -> Any:
        return self.orig if which == "original" else self.edit

    # ---- teacher-forced
    def _tokenize(self, texts: list[str]) -> list[list[int]]:
        return [self.tok(text, add_special_tokens=True)["input_ids"] for text in texts]

    def _teacher_forced(self, request: Json, store: EditView, out_dir: str) -> Json:
        torch, returns = self.torch, request["return"]
        token_ids = self._tokenize(request["texts"])
        total = sum(len(padded_ids) for padded_ids in token_ids)
        if total > MAX_TOTAL_TOKENS:
            raise BadRequest(f"{total} tokens in total exceeds the limit of {MAX_TOTAL_TOKENS}")
        if returns.get("attn_layers"):
            raise BadRequest("attention probabilities are not available in this build")
        max_length = max(len(padded_ids) for padded_ids in token_ids)
        n_texts = len(token_ids)
        estimated_bytes = 0
        estimated_bytes += 4 * n_texts * (max_length - 1) if returns.get("token_logprobs") else 0
        estimated_bytes += 8 * n_texts * (max_length - 1) * returns.get("topk", 0)
        estimated_bytes += 4 * n_texts * max_length * self.profile.d_model * len(
            returns.get("hidden_states", [])
        ) + 4 * n_texts * max_length * self.profile.d_mlp * len(returns.get("mlp_act", []))
        if estimated_bytes > MAX_RETURN_BYTES:
            raise BadRequest(
                f"the requested outputs would be about {estimated_bytes / 1e9:.1f} GB; ask for fewer texts, layers or "
                "tokens"
            )
        model = self._model(request["model"])
        if request["model"] == "edited":
            self.sync(store)
        os.makedirs(out_dir, exist_ok=True)
        plan = self._plan_hooks(request, model) if request.get("hooks") else None
        hook_state: dict[str, Any] = {}
        captured_rows: dict[int, np.ndarray] = {}
        hook_handles = self._install_hooks(plan, hook_state, captured_rows) if plan else []
        order = sorted(range(n_texts), key=lambda i: len(token_ids[i]))
        hs_layers, mlp_layers = returns.get("hidden_states", []), returns.get("mlp_act", [])
        lp_all = np.full((n_texts, max_length - 1), np.nan, np.float32) if returns.get("token_logprobs") else None
        topk = returns.get("topk")
        tk_i = np.full((n_texts, max_length - 1, topk), -1, np.int32) if topk else None
        tk_v = np.full((n_texts, max_length - 1, topk), np.nan, np.float32) if topk else None
        hidden_buffers = {
            layer: np.zeros((n_texts, max_length, self.profile.d_model), np.float32) for layer in hs_layers
        }
        mlp_acts = {layer: np.zeros((n_texts, max_length, self.profile.d_mlp), np.float32) for layer in mlp_layers}
        hooks: list[Any] = []
        captured: dict[int, Any] = {}
        for layer in mlp_layers:
            hidden_module = model.get_submodule(self.profile.resolve("mlp_hidden", layer)[0])
            hooks.append(
                hidden_module.register_forward_hook(
                    lambda module, inputs, output, layer=layer: captured.__setitem__(layer, inputs[0].detach())
                )
            )
        means = [0.0] * n_texts
        try:
            cursor = 0
            while cursor < n_texts:
                batch: list[int] = []
                longest = 0
                while (
                    cursor < n_texts
                ):  # texts are sorted by length: take at least one, stop when the token budget would be exceeded
                    cand = max(longest, len(token_ids[order[cursor]]))
                    if batch and (len(batch) + 1) * cand > self.tf_batch_tokens:
                        break
                    batch.append(order[cursor])
                    longest = cand
                    cursor += 1
                longest_length = longest
                pad_id = self.tok.pad_token_id or 0
                padded_ids = torch.tensor(
                    [token_ids[i] + [pad_id] * (longest_length - len(token_ids[i])) for i in batch], device=self.device
                )
                mask = torch.tensor(
                    [[1] * len(token_ids[i]) + [0] * (longest_length - len(token_ids[i])) for i in batch],
                    device=self.device,
                )
                if plan:
                    rows = [(row, pos, gid) for row, i in enumerate(batch) for pos, gid in plan["rows_of"][i]]
                    hook_state["index"] = tuple(
                        torch.tensor([entry[k] for entry in rows], device=self.device) for k in range(3)
                    )
                    hook_state["global_rows"] = np.array([entry[2] for entry in rows])
                with torch.inference_mode():
                    output = model(input_ids=padded_ids, attention_mask=mask, output_hidden_states=bool(hs_layers))
                for row, i in enumerate(batch):
                    length = len(token_ids[i])
                    log_probs = torch.log_softmax(output.logits[row, : length - 1].float(), -1)
                    targets = padded_ids[row, 1:length]
                    token_logprobs = log_probs.gather(1, targets[:, None])[:, 0]
                    means[i] = float(token_logprobs.mean()) if length > 1 else 0.0
                    if lp_all is not None:
                        lp_all[i, : length - 1] = token_logprobs.cpu().numpy()
                    if topk:
                        topk_values, topk_indices = log_probs.topk(topk, -1)
                        tk_v[i, : length - 1], tk_i[i, : length - 1] = (  # type: ignore[index]  # set whenever topk is
                            topk_values.cpu().numpy(),
                            topk_indices.cpu().numpy().astype(np.int32),
                        )
                    for layer in hs_layers:
                        hidden_buffers[layer][i, :length] = (
                            output.hidden_states[layer][row, :length].float().cpu().numpy()
                        )
                    for layer in mlp_layers:
                        mlp_acts[layer][i, :length] = captured[layer][row, :length].float().cpu().numpy()
        finally:
            for hook in hooks + hook_handles:
                hook.remove()
        files = {}

        def save(name: str, array: np.ndarray) -> None:
            np.save(os.path.join(out_dir, name + ".npy"), array)
            files[name] = list(array.shape)

        save(
            "input_ids",
            np.array([padded_ids + [-1] * (max_length - len(padded_ids)) for padded_ids in token_ids], np.int32),
        )
        if lp_all is not None:
            save("token_logprobs", lp_all)
        if topk:
            save("topk_ids", tk_i)  # type: ignore[arg-type]  # set whenever topk is
            save("topk_logprobs", tk_v)  # type: ignore[arg-type]
        for layer in hs_layers:
            save(f"hidden_{layer}", hidden_buffers[layer])
        for layer in mlp_layers:
            save(f"mlp_act_{layer}", mlp_acts[layer])
        hook_summary = []
        if plan:
            save("rows", np.array(plan["row_text_position"], np.int32))
            for hook_spec in plan["specs"]:
                entry = {key: hook_spec[key] for key in ("i", "point", "action", "module", "side")}
                if hook_spec["hook"]["action"] == "capture":
                    save(f"hook_{hook_spec['i']}", captured_rows[hook_spec["i"]])
                    entry["file"] = f"hook_{hook_spec['i']}.npy"
                    entry["shape"] = list(captured_rows[hook_spec["i"]].shape)
                hook_summary.append(entry)
        return {
            "ok": True,
            "type": "teacher_forced",
            **({"hooks": hook_summary, "rows": len(plan["row_text_position"])} if plan else {}),
            "model": request["model"],
            "lengths": [len(padded_ids) for padded_ids in token_ids],
            "files": files,
            "edited_tensors": len(store.edited()) if request["model"] == "edited" else 0,
            "mean_token_logprob": [round(mean_value, 5) for mean_value in means],
        }

    # ---- hooks (teacher-forced)
    def _plan_hooks(self, request: Json, model: Any) -> Json:
        """Resolve the request's positions into rows, and its points into modules, before anything runs."""
        from wsp.harness.service import hooks as hook_module

        texts = request["texts"]
        encoded = self.tok(texts, add_special_tokens=True, return_offsets_mapping=True)
        rows_of: list[list[tuple[int, int]]] = []
        row_text_position: list[tuple[int, int]] = []
        for text_index, text in enumerate(texts):
            offsets = [(int(start), int(stop)) for start, stop in encoded["offset_mapping"][text_index]]
            positions = hook_module.resolve_positions(request["positions"], text, offsets, text_index)
            rows_of.append([(position, len(row_text_position) + k) for k, position in enumerate(positions)])
            row_text_position += [(text_index, position) for position in positions]
            if len(row_text_position) > hook_module.MAX_HOOK_ROWS:
                raise BadRequest(
                    f"more than {hook_module.MAX_HOOK_ROWS} positions in all: use fewer texts or positions"
                )
        specs = self._hook_specs(request["hooks"], model, len(row_text_position))
        return {"rows_of": rows_of, "row_text_position": row_text_position, "specs": specs}

    def _hook_specs(self, hooks: list[Json], model: Any, n_rows: int | None) -> list[Json]:
        """Each hook with its module and loaded values. Values are one vector [width], or one row per planned position
        [n_rows, width] where the positions are planned in advance (`n_rows` given)."""
        from wsp.harness.service import hooks as hook_module

        shapes = "[width]" if n_rows is None else f"[width] or [{n_rows} rows, width]"
        specs = []
        for index, hook in enumerate(hooks):
            path, side = hook_module.parse_point(hook["point"], self.profile)
            try:
                module = model.get_submodule(path)
            except AttributeError:
                raise BadRequest(f"hook {index}: the model has no module {path!r}") from None
            values = None
            if hook["action"] in ("add", "replace"):
                if "values_file" not in hook:
                    raise BadRequest(f"hook {index}: the values file was not attached")
                loaded = np.load(hook["values_file"], allow_pickle=False)
                if loaded.dtype.kind not in "fiu" or not np.all(np.isfinite(loaded)):
                    raise BadRequest(f"hook {index}: the values must be finite numbers")
                if loaded.ndim != 1 and not (loaded.ndim == 2 and loaded.shape[0] == n_rows):
                    raise BadRequest(f"hook {index}: the values must have shape {shapes}")
                values = self.torch.from_numpy(loaded.astype(np.float32)).to(self.device)
            specs.append(
                {"i": index, "hook": hook, "point": hook["point"], "action": hook["action"], "module": path}
                | {"side": side, "module_object": module, "values": values}
            )
        return specs

    @staticmethod
    def _apply_actions(selected: Any, group: list[Json], row_ids: Any = None) -> Any:
        """The activations `selected` [rows, width] after the group's add, replace, scale and ablate hooks, in order
        (a capture changes nothing). `row_ids` picks each row's values where a hook has one row of values per
        position."""
        width = selected.shape[-1]
        for spec in group:
            hook, action = spec["hook"], spec["action"]
            if action in ("add", "replace"):
                values = spec["values"]
                if values.shape[-1] != width:
                    raise BadRequest(
                        f"hook {spec['i']}: the values have width {values.shape[-1]}, the point has {width}"
                    )
                chosen = values if values.dim() == 1 else values[row_ids]
                selected = selected + chosen if action == "add" else chosen.expand(selected.shape).clone()
            elif action in ("scale", "ablate"):
                factor = hook.get("factor", 0.0) if action == "scale" else 0.0
                start, stop = hook.get("dims", [0, width])
                if stop > width:
                    raise BadRequest(f"hook {spec['i']}: dims go past the width of the point ({width})")
                selected = selected.clone()
                selected[:, start:stop] = selected[:, start:stop] * factor
        return selected

    @staticmethod
    def _register(specs: list[Json], modify: Callable[[Any, list[Json]], Any]) -> list[Any]:
        """One torch hook per (module, side): `modify(tensor, hooks of that point)` returns the tensor to pass on."""
        groups: dict[tuple[str, str], list[Json]] = {}
        for spec in specs:
            groups.setdefault((spec["module"], spec["side"]), []).append(spec)
        handles = []
        for (_, side), group in groups.items():
            module = group[0]["module_object"]
            if side == "output":

                def after(_module: Any, _inputs: Any, output: Any, group: list[Json] = group) -> Any:
                    if isinstance(output, tuple):
                        return (modify(output[0], group), *output[1:])
                    return modify(output, group)

                handles.append(module.register_forward_hook(after))
            else:

                def before(_module: Any, args: Any, kwargs: Any, group: list[Json] = group) -> Any:
                    if not args:
                        raise BadRequest("this module takes its input by keyword: hook its output instead")
                    return (modify(args[0], group), *args[1:]), kwargs

                handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
        return handles

    def _install_hooks(self, plan: Json, state: Json, captured_rows: dict[int, np.ndarray]) -> list[Any]:
        """Register the hooks of a teacher-forced request; each applies its hooks to the planned rows in list order."""
        total_rows = len(plan["row_text_position"])

        def modify(tensor: Any, group: list[Json]) -> Any:
            if tensor.dim() != 3:
                raise BadRequest(
                    f"the point {group[0]['point']!r} has shape {list(tensor.shape)}, not [batch, tokens, width]"
                )
            batch_rows, positions, global_ids = state["index"]
            selected = tensor[batch_rows, positions].float()
            for spec in group:  # in list order: a capture sees what the hooks before it did
                if spec["action"] != "capture":
                    selected = self._apply_actions(selected, [spec], global_ids)
                    continue
                if spec["i"] not in captured_rows:
                    if 4 * total_rows * selected.shape[-1] * (len(captured_rows) + 1) > MAX_RETURN_BYTES:
                        raise BadRequest("the captured activations would be too large: use fewer rows or points")
                    captured_rows[spec["i"]] = np.zeros((total_rows, selected.shape[-1]), np.float32)
                captured_rows[spec["i"]][state["global_rows"]] = selected.cpu().numpy()
            if all(spec["action"] == "capture" for spec in group):
                return tensor
            patched = tensor.clone()
            patched[batch_rows, positions] = selected.to(tensor.dtype)
            return patched

        return self._register(plan["specs"], modify)

    def _install_generation_hooks(self, model: Any, specs: list[Json], positions: str) -> list[Any]:
        """Register the hooks of a generation: a hook on the model notes, for every forward call, which positions the
        selector covers (the first call sees the whole left-padded prompt, the later ones one new token per row), and
        the hooks of each point are applied there."""
        torch = self.torch
        state: dict[str, Any] = {}

        def note_call(_module: Any, _args: Any, kwargs: Any) -> None:
            input_ids, mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
            if input_ids is None or mask is None:
                raise BadRequest("hooks on generation need input_ids and an attention mask")
            length = input_ids.shape[1]
            if length == mask.shape[1]:  # the prompt
                selected = mask.bool() if positions == "all" else torch.zeros_like(mask, dtype=torch.bool)
                selected[:, -1] = True  # left-padded: the last prompt token predicts the first generated token
            elif length == 1:  # one new token per row, the rest is cached
                selected = torch.ones_like(input_ids, dtype=torch.bool)
            else:
                raise BadRequest("hooks on generation need cached decoding (one new token per step)")
            state["selected"] = selected

        def modify(tensor: Any, group: list[Json]) -> Any:
            selected = state["selected"]
            if tensor.dim() != 3 or tuple(tensor.shape[:2]) != tuple(selected.shape):
                raise BadRequest(
                    f"the point {group[0]['point']!r} has shape {list(tensor.shape)}, not [batch, tokens, width]"
                )
            patched = tensor.clone()
            patched[selected] = self._apply_actions(tensor[selected].float(), group).to(tensor.dtype)
            return patched

        return [model.register_forward_pre_hook(note_call, with_kwargs=True), *self._register(specs, modify)]

    # ---- generation (greedy, fixed prompts)
    def _generate_one(
        self, which: str, items: list[Item], max_tokens: int, hooks: tuple[list[Json], str] | None = None
    ) -> list[Json]:
        """Greedy answers of one model to the items' evaluation prompts; `hooks` = (planned hooks, positions)."""
        from dataclasses import replace
        from wsp import generate as wsp_generate
        from wsp.synth import score as synth_score

        prompts = [synth_score.render(self.tok, item, self.mode) for item in items]
        handles = self._install_generation_hooks(self._model(which), *hooks) if hooks else []
        try:
            recs, _ = wsp_generate.generate_hf(
                self._model(which),
                self.tok,
                prompts,
                1,
                replace(wsp_generate.GEMMA3, temperature=0.0, max_tokens=max_tokens),
                batch_size=self.bs,
                add_special_tokens=True,
                log=lambda *_: None,
            )
        finally:
            for handle in handles:
                handle.remove()
        rows = []
        for record in recs:
            item = items[record["prompt_idx"]]
            rows.append(
                {
                    "id": item["id"],
                    "response": record["text"],
                    "correct": synth_score.grade(item, record["text"], self.mode)["exact_strict"],
                    "n_tokens": record["n_tokens"],
                    "finish_reason": record["finish_reason"],
                }
            )
        return rows

    @staticmethod
    def _by_operation(items: list[Item], values: dict[str, Any], error_name: str = "standard_error") -> Json:
        """Per operation and per (operation, format): the item count and the mean of each named per-item series, with
        its standard error (under `error_name`) when the series is a paired difference (name ending in
        `_difference`)."""
        groups: dict[str, list[int]] = {}
        for index, item in enumerate(items):
            groups.setdefault(item["op"], []).append(index)
            groups.setdefault(f"{item['op']}/{item['format']}", []).append(index)
        table: Json = {}
        for group in sorted(groups):
            indices = groups[group]
            entry: Json = {"items": len(indices)}
            for name, series in values.items():
                chosen = np.asarray(series, float)[indices]
                entry[name] = round(float(chosen.mean()), 4)
                if name.endswith("_difference"):
                    entry[error_name] = (
                        round(float(chosen.std(ddof=1) / np.sqrt(len(chosen))), 4) if len(chosen) > 1 else None
                    )
            table[group] = entry
        return table

    @staticmethod
    def _summ(rows: list[Json]) -> Json:
        n_rows = len(rows)
        wrong = [row for row in rows if not row["correct"] and row["finish_reason"] == "stop"]
        import re

        no_ans = sum(1 for row in wrong if re.match(r"\s*\d", row["response"]) is None)
        return {
            "generations": n_rows,
            "accuracy": round(sum(row["correct"] for row in rows) / n_rows, 4),
            "mean_tokens": round(sum(row["n_tokens"] for row in rows) / n_rows, 1),
            "cut_share": round(sum(row["finish_reason"] == "length" for row in rows) / n_rows, 4),
            "failures": {
                "wrong_answer": len(wrong) - no_ans,
                "no_answer_finished": no_ans,
                "cut_at_max_tokens": sum(row["finish_reason"] == "length" for row in rows),
            },
        }

    def _generate(self, request: Json, store: EditView, out_dir: str) -> Json:
        if request.get("activations"):
            raise BadRequest(
                "activations on generation passes are not available; use a teacher_forced pass on the prompt and the "
                "answer"
            )
        if request["n"] != 1:
            raise BadRequest(
                "decoding is greedy, so n must be 1 (the same request on the same weights gives the same answers)"
            )
        items = [self.items[problem_id] for problem_id in request["problems"]]
        os.makedirs(out_dir, exist_ok=True)
        if request["model"] in ("edited", "both"):
            self.sync(store)
        summaries = {}
        models = ["original", "edited"] if request["model"] == "both" else [request["model"]]
        hooked = models[-1] if request.get("hooks") else None  # with "both", only the edited copy is hooked
        plan = self._hook_specs(request["hooks"], self._model(hooked), None) if hooked else None
        hook_note = (
            {
                "hooks": [{key: spec[key] for key in ("i", "point", "action", "module", "side")} for spec in plan],
                "hooked_model": hooked,
                "positions": request["positions"],
            }
            if plan
            else {}
        )
        for which in models:
            hooks = (plan, request["positions"]) if plan and which == hooked else None
            rows = self._generate_one(which, items, request["max_tokens"], hooks)
            summaries[which] = rows
            with open(os.path.join(out_dir, f"gen_{which}.jsonl"), "w") as file:
                for row in rows:
                    file.write(json.dumps(row) + "\n")
        if request["model"] != "both":
            rows = summaries[request["model"]]
            return {
                "ok": True,
                "type": "generate",
                "model": request["model"],
                **hook_note,
                **self._summ(rows),
                "by_operation": self._by_operation(items, {"accuracy": [row["correct"] for row in rows]}),
            }
        original_correct, edited_correct = (
            np.array([row["correct"] for row in summaries["original"]], float),
            np.array([row["correct"] for row in summaries["edited"]], float),
        )
        differences = edited_correct - original_correct
        return {
            "ok": True,
            "type": "generate",
            "model": "both",
            **hook_note,
            "original": self._summ(summaries["original"]),
            "edited": self._summ(summaries["edited"]),
            "by_operation": self._by_operation(
                items, {"original_accuracy": original_correct, "accuracy_difference": differences}
            ),
            "paired": {
                "items": len(differences),
                "accuracy_difference": round(float(differences.mean()), 4),
                "standard_error": round(float(differences.std(ddof=1) / np.sqrt(len(differences))), 4)
                if len(differences) > 1
                else None,
                "samples_wrong_to_right": int((differences > 0).sum()),
                "samples_right_to_wrong": int((differences < 0).sum()),
            },
        }

    # ---- score (the correct answer's log-probability on the evaluation prompt)
    def _kl(self, request: Json, store: EditView, out_dir: str) -> Json:
        """How far the edited model's next-token distributions are from the original's on the agent's texts."""
        from wsp.harness.evaluation.collateral import collateral_damage

        os.makedirs(out_dir, exist_ok=True)
        self.sync(store)
        measured = collateral_damage(self, request["texts"])
        return {"ok": True, "type": "kl", "edited_tensors": len(store.edited()), **measured}

    def _score(self, request: Json, store: EditView, out_dir: str) -> Json:
        from wsp.synth import score as synth_score

        items = [self.items[problem_id] for problem_id in request["problems"]]
        os.makedirs(out_dir, exist_ok=True)
        if request["model"] in ("edited", "both"):
            self.sync(store)
        records: dict[str, list[Json]] = {}
        for which in ["original", "edited"] if request["model"] == "both" else [request["model"]]:
            records[which] = synth_score.teacher_forced(
                self._model(which), self.tok, items, mode=self.mode, log=lambda *_: None
            )
            with open(os.path.join(out_dir, f"score_{which}.jsonl"), "w") as file:
                for record in records[which]:
                    file.write(json.dumps(record) + "\n")

        def one(rows: list[Json]) -> Json:
            logprobs, exact = [row["answer_logprob"] for row in rows], [float(row["tf_exact"]) for row in rows]
            return {
                "problems": len(rows),
                "mean_answer_logprob": round(float(np.mean(logprobs)), 4),
                "all_digits_top1": round(float(np.mean(exact)), 4),
                "by_operation": self._by_operation(items, {"mean_answer_logprob": logprobs, "all_digits_top1": exact}),
            }

        summary: Json = {
            "ok": True,
            "type": "score",
            "model": request["model"],
            "edited_tensors": len(store.edited()) if request["model"] != "original" else 0,
            "files": {f"score_{which}.jsonl": len(rows) for which, rows in records.items()},
        }
        if request["model"] != "both":
            return {**summary, **one(records[request["model"]])}
        logprob_differences = np.array([row["answer_logprob"] for row in records["edited"]]) - np.array(
            [row["answer_logprob"] for row in records["original"]]
        )
        exact_differences = np.array([float(row["tf_exact"]) for row in records["edited"]]) - np.array(
            [float(row["tf_exact"]) for row in records["original"]]
        )
        n_items = len(items)
        summary.update(
            original=one(records["original"]),
            edited=one(records["edited"]),
            paired_score={
                "items": n_items,
                "answer_logprob_difference": round(float(logprob_differences.mean()), 4),
                "logprob_standard_error": round(float(logprob_differences.std(ddof=1) / np.sqrt(n_items)), 4)
                if n_items > 1
                else None,
                "all_digits_top1_difference": round(float(exact_differences.mean()), 4),
                "problems_better": int((logprob_differences > 0).sum()),
                "problems_worse": int((logprob_differences < 0).sum()),
            },
            by_operation=self._by_operation(
                items,
                {"answer_logprob_difference": logprob_differences, "all_digits_top1_change": exact_differences},
                "logprob_standard_error",
            ),
        )
        return summary

    def run(self, request: Json, store: EditView, out_dir: str, call_index: int) -> Json:
        """Execute one forward-pass request; writes its result under `out_dir` as call `call_index`."""
        handlers = {
            "generate": self._generate,
            "score": self._score,
            "teacher_forced": self._teacher_forced,
            "kl": self._kl,
        }
        return handlers[request["type"]](request, store, out_dir)
