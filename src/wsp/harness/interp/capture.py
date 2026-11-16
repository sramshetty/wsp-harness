"""Capture the activations the Gemma Scope files read: a decoder layer's output (the residual stream), the MLP's input
(after its pre-feedforward norm) and the MLP's output (after its post-feedforward norm)."""

from __future__ import annotations

from collections.abc import Iterable

from wsp.harness.profile import ModelProfile

from typing import Any

SITES = ("resid", "mlp_in", "mlp_out")
# a site is read at the profile point that holds its activation (an MLP's output is read after its post-feedforward
# norm where the model has one: that is where the Gemma Scope transcoders write)
SITE_POINTS = {"resid": ("resid",), "mlp_in": ("mlp_in",), "mlp_out": ("mlp_post", "mlp_out")}


def site_module(model: Any, profile: ModelProfile, site: str, layer: int) -> Any:
    """The module of `model` whose output is the site at `layer`."""
    point = next(name for name in SITE_POINTS[site] if name in profile.points)
    path, side = profile.resolve(point, layer)
    assert side == "output", f"site {site} is read at an output"
    return model.get_submodule(path)


def capture_activations(
    model: Any,
    token_ids: list[list[int]],
    layers: Iterable[int],
    sites: Iterable[str],
    device: str | None = None,
    profile: ModelProfile | None = None,
) -> dict[tuple[str, int], list[Any]]:
    """Run `model` over each token sequence (one at a time); return {(site, layer): [tensor [T, d_model] per sequence]}.

    Args:
        model: a loaded Hugging Face causal LM.
        token_ids: the token ids of each text, beginning with the beginning-of-sequence tokens.
        layers: decoder layers to read.
        sites: any of SITES.
        device: where the model lives (default: the model's own device).
        profile: where the sites are in this model (default: Gemma 3 270M).

    Returns:
        float32 CPU tensors, one per sequence, for every (site, layer) asked for.
    """
    import torch

    device = device or str(model.device)
    profile = profile or ModelProfile.gemma3_270m()
    wanted = [(site, layer) for layer in layers for site in sites]
    captured: dict[tuple[str, int], list[Any]] = {key: [] for key in wanted}
    handles = []
    for site, layer_index in wanted:
        module = site_module(model, profile, site, layer_index)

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
