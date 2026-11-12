"""A model profile: the architecture facts the harness needs (sizes, where each part of a layer lives, which tensors are
protected), read from the checkpoint's `config.json` so that no tool hard-codes one model.

A profile names hook *points* (`resid`, `attn_in`, `attn_out`, `mlp_in`, `mlp_hidden`, `mlp_out`, ...) as a module path
template and a side (the module's input or output). The tools resolve a point to a module of the loaded model, and any
module path of the model can also be used directly, so a model that no table covers still works. Known families
(Gemma 2 and 3, and the Llama-like families Llama, Mistral and Qwen) get a table; an unknown family gets sizes, the
standard protected tensor names and no aliases."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field

from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

GEMMA_FAMILIES = ("gemma2", "gemma3", "gemma3_text")
LLAMA_LIKE_FAMILIES = ("llama", "mistral", "qwen2", "qwen3", "gemma", "phi3")
LAYER = "model.layers.{layer}"
POINT_DESCRIPTIONS = {
    "resid": "the residual stream after the layer (the decoder layer's output)",
    "attn_in": "the input of the attention output projection (the heads' outputs, concatenated)",
    "attn_out": "the output of the attention output projection, before any norm that follows",
    "attn_post": "the attention output after its post-attention norm, as it is added to the residual stream",
    "mlp_in": "the MLP's input (after the norm that precedes it)",
    "mlp_hidden": "the input of the MLP's down projection (the gated hidden activations)",
    "mlp_out": "the output of the MLP's down projection, before any norm that follows",
    "mlp_post": "the MLP output after its post-feedforward norm, as it is added to the residual stream",
}
GEMMA_POINTS = {
    "resid": (LAYER, "output"),
    "attn_in": (LAYER + ".self_attn.o_proj", "input"),
    "attn_out": (LAYER + ".self_attn.o_proj", "output"),
    "attn_post": (LAYER + ".post_attention_layernorm", "output"),
    "mlp_in": (LAYER + ".pre_feedforward_layernorm", "output"),
    "mlp_hidden": (LAYER + ".mlp.down_proj", "input"),
    "mlp_out": (LAYER + ".mlp.down_proj", "output"),
    "mlp_post": (LAYER + ".post_feedforward_layernorm", "output"),
}
LLAMA_LIKE_POINTS = {
    "resid": (LAYER, "output"),
    "attn_in": (LAYER + ".self_attn.o_proj", "input"),
    "attn_out": (LAYER + ".self_attn.o_proj", "output"),
    "mlp_in": (LAYER + ".post_attention_layernorm", "output"),
    "mlp_hidden": (LAYER + ".mlp.down_proj", "input"),
    "mlp_out": (LAYER + ".mlp.down_proj", "output"),
}
PROTECTED_NAMES = {
    "model.norm.weight": "the final norm",
    "model.embed_tokens.weight": "the embedding / output matrix",
    "lm_head.weight": "the output matrix",
}


class UnknownPoint(ValueError):
    """The point is not an alias of the profile and not a module path."""


@dataclass(frozen=True)
class ModelProfile:
    """What the harness knows about the model it runs: sizes, where a layer's parts live, protected tensors."""

    family: str
    n_layers: int
    d_model: int
    d_mlp: int
    weight_dtype: str
    full_attention_layers: tuple[int, ...]
    protected: Mapping[str, str]
    points: Mapping[str, tuple[str, str]] = field(default_factory=dict)

    # ---- points
    def aliases(self) -> list[str]:
        """The point names this profile defines."""
        return sorted(self.points)

    def resolve(self, point: str, layer: int | None = None) -> tuple[str, str]:
        """The (module path, side) of a point: an alias with its layer, or a raw `module.path[:input|output]`.

        Args:
            point: an alias such as `attn_in` (needs `layer`), or a module path with an optional `:input` or
                `:output` suffix (output by default).
            layer: the layer of an alias.

        Raises:
            UnknownPoint: an unknown alias, a layer outside the model, or a missing layer.
        """
        if point in self.points:
            if layer is None or isinstance(layer, bool) or not 0 <= layer < self.n_layers:
                raise UnknownPoint(f"{point} needs a layer in [0, {self.n_layers - 1}]")
            template, side = self.points[point]
            return template.format(layer=layer), side
        path, _, side = point.partition(":")
        if not path or side not in ("", "input", "output"):
            raise UnknownPoint(
                f"unknown point {point!r}: use one of {self.aliases()} with a layer, or a module path of the model "
                "with an optional :input or :output"
            )
        return path, side or "output"

    # ---- request limits
    def apply_caps(self, caps: Mapping[str, Any]) -> dict[str, Any]:
        """`caps` with the model's own layer count and full-attention layers."""
        return {**caps, "n_layers": self.n_layers, "full_attention_layers": self.full_attention_layers}

    # ---- construction
    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> ModelProfile:
        """The profile of a Hugging Face config dictionary (a nested `text_config` is used when there is one)."""
        text = config.get("text_config", config)
        family = str(config.get("model_type", text.get("model_type", "unknown")))
        n_layers = int(text["num_hidden_layers"])
        layer_types = text.get("layer_types")
        full = (
            tuple(i for i, kind in enumerate(layer_types) if kind == "full_attention")
            if layer_types
            else tuple(range(n_layers))
        )
        tied = bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
        protected = {
            name: reason + (" (tied)" if tied and name != "model.norm.weight" else "")
            for name, reason in PROTECTED_NAMES.items()
        }
        if family in GEMMA_FAMILIES:
            points = GEMMA_POINTS
        elif family in LLAMA_LIKE_FAMILIES:
            points = LLAMA_LIKE_POINTS
        else:
            logger.warning("no point table for model family %r: only module paths can be hooked", family)
            points = {}
        return cls(
            family=family,
            n_layers=n_layers,
            d_model=int(text["hidden_size"]),
            d_mlp=int(text["intermediate_size"]),
            weight_dtype=str(text.get("dtype") or text.get("torch_dtype") or config.get("torch_dtype") or "bfloat16"),
            full_attention_layers=full,
            protected=protected,
            points=dict(points),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str) -> ModelProfile:
        """The profile of the checkpoint in `model_dir` (Gemma 3 270M when the folder has no config.json, which is
        what the small test checkpoints rely on)."""
        path = os.path.join(model_dir, "config.json")
        if not os.path.exists(path):
            return cls.gemma3_270m()
        return cls.from_config(json.load(open(path)))

    @classmethod
    def gemma3_270m(cls) -> ModelProfile:
        """Gemma 3 270M IT, the model of the original experiments."""
        return cls(
            family="gemma3_text",
            n_layers=18,
            d_model=640,
            d_mlp=2048,
            weight_dtype="bfloat16",
            full_attention_layers=(5, 11, 17),
            protected={**PROTECTED_NAMES, "model.embed_tokens.weight": "the embedding / output matrix (tied)"},
            points=dict(GEMMA_POINTS),
        )
