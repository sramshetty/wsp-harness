"""Capture the activations the Gemma Scope files read: a decoder layer's output (the residual stream), the MLP's input
(after its pre-feedforward norm) and the MLP's output (after its post-feedforward norm)."""

from __future__ import annotations

from collections.abc import Iterable

from typing import Any

SITES = ("resid", "mlp_in", "mlp_out")
HOOK_POINTS = {
    "resid": "model.layers.{layer}.output",
    "mlp_in": "model.layers.{layer}.pre_feedforward_layernorm.output",
    "mlp_out": "model.layers.{layer}.post_feedforward_layernorm.output",
}


def hook_point(site: str, layer: int) -> str:
    """The HuggingFace module name whose output is the site (the names used in Gemma Scope's config files)."""
    return HOOK_POINTS[site].format(layer=layer)


def capture_activations(
    model: Any, token_ids: list[list[int]], layers: Iterable[int], sites: Iterable[str], device: str = "cuda"
) -> dict[tuple[str, int], list[Any]]:
    """Run `model` over each token sequence (one at a time) and return {(site, layer): [tensor [T, 640] per sequence]}.

    Args:
        model: a loaded HF Gemma 3 causal LM.
        token_ids: the token ids of each text, beginning with the beginning-of-sequence tokens.
        layers: decoder layers to read.
        sites: any of SITES.
        device: where the model lives.

    Returns:
        float32 CPU tensors, one per sequence, for every (site, layer) asked for.
    """
    import torch

    wanted = [(site, layer) for layer in layers for site in sites]
    captured: dict[tuple[str, int], list[Any]] = {key: [] for key in wanted}
    handles = []
    for site, layer_index in wanted:
        module = model.model.layers[layer_index]
        if site != "resid":
            module = getattr(module, "pre_feedforward_layernorm" if site == "mlp_in" else "post_feedforward_layernorm")

        def grab(_module: Any, _args: Any, output: Any, key: tuple[str, int] = (site, layer_index)) -> None:
            tensor = output[0] if isinstance(output, tuple) else output
            captured[key].append(tensor.detach().float()[0].cpu())

        handles.append(module.register_forward_hook(grab))
    try:
        with torch.no_grad():
            for ids in token_ids:
                model(input_ids=torch.tensor([ids], device=device))
    finally:
        for handle in handles:
            handle.remove()
    return captured
