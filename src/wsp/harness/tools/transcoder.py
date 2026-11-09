"""`transcoder`: read one MLP block through a Gemma Scope skip-transcoder."""

from __future__ import annotations

from wsp.harness.tools.scope import ScopeTool


class TranscoderTool(ScopeTool):
    """MLP skip-transcoders: which features of an MLP's input drive its output, and what that output direction is."""

    name = "transcoder"
    kind = "transcoder"
    verb = "predicts"
    description = (
        "Read one MLP block through a skip-transcoder from Gemma Scope. A transcoder imitates what an MLP does, "
        "from its input to its output, through a sparse list of features. Each feature has an encoder direction "
        "(what in the MLP's input switches it on) and a decoder direction (what it adds to the MLP's output, "
        "measured after the post-feedforward norm); a linear skip path carries the rest. Mechanistic use: find "
        "which MLP features write toward the answer digit or away from it at a token, and get the output "
        "direction an edit of that layer's `down_proj` would have to change (divide a decoder direction by 1 + "
        "the `post_feedforward_layernorm` weight to express it before the norm; the per-token norm scaling makes "
        "this approximate). Actions: `list`, `feature_info` (the tokens a feature raises and lowers; its vectors "
        "in /work) and `decode` (turn chosen features and values back into an MLP-output vector, without the skip"
        " path) are free; `features` (top features at chosen positions, with the error of the prediction of the "
        "real MLP output), `encode` (every active feature at chosen positions, written to /work; several "
        "`layers` in one call) and `fidelity` (per-layer prediction quality) run the model and cost one model "
        "call each. It only approximates the MLP,"
        " so read the error it reports. To turn a feature into an edit, add a rank-1 term u v^T to `down_proj`, "
        "with u the corrected decoder direction and v a vector over the 2,048 hidden units whose product with the "
        "hidden state follows the feature; it must be large enough to survive bfloat16 rounding. It never changes "
        "weights; what to edit is your decision."
    )

    def sites(self) -> tuple[str, str]:
        """A transcoder reads the MLP's normed input and is compared with the MLP's output after its post-norm."""
        return ("mlp_in", "mlp_out")

    def space_note(self, layer: int) -> str:
        """A transcoder's decoder writes into the MLP-output space; the skip path is added only when predicting."""
        return (
            f"a vector in the MLP-output space of layer {layer} (after the post-feedforward norm; the skip path is "
            "not included)"
        )
