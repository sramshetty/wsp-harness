"""`sae`: read the residual stream through a Gemma Scope sparse autoencoder."""

from __future__ import annotations

from wsp.harness.tools.scope import ScopeTool


class SaeTool(ScopeTool):
    """Residual-stream SAEs: which features are active at a token, and where the model goes odd."""

    name = "sae"
    kind = "sae"
    verb = "rebuilds"
    description = (
        "Read the model's residual stream through a sparse autoencoder (SAE) from Gemma Scope. An SAE rewrites "
        "the numbers a layer outputs at each token (one per model dimension) as a sparse list of features (only a "
        "small share of the thousands are "
        "nonzero); each feature adds one fixed direction to the residual stream and often has a recognisable "
        "meaning, such as 'a digit comes next'. Mechanistic use: see which features are active at a token you "
        "care about (for example the position before the answer digit) and which output tokens each raises, to "
        "find what the network computes there; and use `fidelity` to find the layer where its activations stop "
        "looking like those of the model the SAE was trained on (the reconstruction gets worse where something "
        "has been damaged or edited). Actions: `list`, `feature_info` (the tokens a feature raises and lowers; "
        "its vectors in /work) and `decode` (turn chosen features and values back into a residual-stream vector) "
        "are free; `features` (top features at chosen positions), `encode` (every active feature at chosen "
        "positions, written to /work; several `layers` in one call) and `fidelity` (per-layer reconstruction "
        "quality) run the model and cost one model call each. An SAE only approximates the model, so read the "
        "reconstruction error it reports. It"
        " never changes weights; what to edit is your decision."
    )

    def sites(self) -> tuple[str, str]:
        """An SAE reads a layer's output (the residual stream) and rebuilds the same activation."""
        return ("resid", "resid")

    def space_note(self, layer: int) -> str:
        """The residual stream after the layer is where an SAE's decoder writes."""
        return f"a vector in the residual stream after layer {layer}"
