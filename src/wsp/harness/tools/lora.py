"""`lora`: replace a weight matrix by `original + scale * B @ A`, a low-rank (LoRA-style) change the agent computes."""

from __future__ import annotations

import logging
import os

import numpy as np

from wsp.harness.state.edits import MAX_LORA_RANK, EditRefused
from wsp.harness.tools.base import Tool

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

logger = logging.getLogger(__name__)
MAX_FACTOR_BYTES = 200_000_000


class LoraTool(Tool):
    """Merge a low-rank adapter into one tensor, through the same guard as `save_edit`."""

    name = "lora"
    section = "edit"
    description = (
        "Set a low-rank (LoRA-style) change on one weight matrix: the tensor becomes original + scale * (B @ A), "
        f"where A is [rank, in_features] and B is [out_features, rank] (rank at most {MAX_LORA_RANK}), both .npy files "
        "you computed and saved under /work. The adapter is merged into the weights (the model keeps its "
        "architecture), rounded to bfloat16 and goes through the same guard as save_edit. Rounding adds noise to a "
        "small change and removes one below bfloat16 resolution; the result gives the cosine between the change you "
        "intended and the one stored (near 1 is faithful; much lower means make the change larger). Calling it "
        "again for the same tensor replaces the earlier change of that tensor; drop_edit(name) removes it. Free: it "
        "runs no model; measure the result with forward_pass. Use it to change many weights of several matrices at "
        "once with a few parameters, for example one matrix per layer you want to adapt. Weights come from your own "
        "analysis or your own search; no training or fitting loops."
    )
    properties = {
        "tensor": {
            "type": "string",
            "description": "the name of a 2-D weight matrix of the model (an attention or MLP projection)",
        },
        "a_file": {"type": "string", "description": "a /work path to a .npy file holding A [rank, in_features]"},
        "b_file": {"type": "string", "description": "a /work path to a .npy file holding B [out_features, rank]"},
        "scale": {"type": "number", "description": "multiplier on B @ A; default 1"},
    }
    required = ("tensor", "a_file", "b_file")

    def run(  # type: ignore[override]  # keyword args per contract
        self, context: RunContext, tensor: str = "", a_file: str = "", b_file: str = "", scale: float = 1.0
    ) -> str:
        """Load the factors from /work and store the merged tensor."""
        try:
            if isinstance(scale, bool) or not isinstance(scale, (int, float)):
                raise EditRefused("low-rank refused: scale must be a number")
            result = context.store.save_low_rank(
                tensor, self._load(context, a_file, "a_file"), self._load(context, b_file, "b_file"), float(scale)
            )
        except EditRefused as refusal:
            context.refuse("bad_request", self.name, error=str(refusal))
            return f"Refused (free): {refusal}"
        context.record_audit("lora", tensor=tensor, scale=scale, **{k: v for k, v in result.items() if k != "name"})
        context.record_audit("edit_hash", state_hash=context.store.state_hash(), edited=context.store.edited())
        context.save_state()
        logger.info("low-rank change of %s stored (rank %s)", tensor, result["rank"])
        return (
            f"{tensor}: original + {scale:g} * B @ A stored, rank {result['rank']}, "
            f"{result['changed_entries']} entries changed, relative size of the change "
            f"{result['relative_change']:.4f}; cosine between the intended and the stored change "
            f"{result['cosine_with_intended_change']:.3f} (bfloat16 rounding). The edit is now part of the edited "
            f"model (state {result['state_hash'][:12]})."
        )

    @staticmethod
    def _load(context: RunContext, path: str, label: str) -> np.ndarray:
        """A .npy array from /work; the path is untrusted so it must stay inside the run's work folder."""
        if not isinstance(path, str) or not path.startswith("/work/"):
            raise EditRefused(f"low-rank refused: {label} must be a path under /work/")
        work = os.path.realpath(os.path.join(context.dir, "work"))
        real = os.path.realpath(os.path.join(work, path[len("/work/") :]))
        if not real.startswith(work + os.sep) or not os.path.isfile(real):
            raise EditRefused(f"low-rank refused: {label} {path} does not exist under /work")
        if os.path.getsize(real) > MAX_FACTOR_BYTES:
            raise EditRefused(f"low-rank refused: {label} {path} is larger than {MAX_FACTOR_BYTES // 1_000_000} MB")
        try:
            return np.load(real, allow_pickle=False)
        except (ValueError, OSError):
            raise EditRefused(f"low-rank refused: {label} {path} is not a .npy array") from None
