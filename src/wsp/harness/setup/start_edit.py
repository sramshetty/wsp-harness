"""Starting a run from an existing edit (a warm start): the exported final edit of an earlier run is put into the edit
store before the agent's first turn, through the same guard as any other edit."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import numpy as np

from wsp.harness.kernel.runtime import stnp
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext


def final_dir_of(path: str) -> str:
    """The folder holding manifest.json and edit.npz, given it, a run's `run` folder or a run folder."""
    path = os.path.abspath(os.path.expanduser(path))
    for candidate in (path, os.path.join(path, "final"), os.path.join(path, "run", "final")):
        if os.path.exists(os.path.join(candidate, "manifest.json")):
            return candidate
    raise FileNotFoundError(f"no exported edit (final/manifest.json) under {path}")


def preload_edit(context: RunContext, path: str) -> Json:
    """Store the exported edit at `path` as the run's starting edit.

    Args:
        context: a run that has no edits yet.
        path: an exported edit, or the run folder that holds one.

    Returns:
        {"source", "state_hash", "tensors"} as recorded in the run's audit log.

    Raises:
        ValueError: the run already has edits, the edit is empty, it was made for other base weights, or the stored
            state does not hash to the source's.
        EditRefused: the edit guard refuses a tensor.
    """
    final_dir = final_dir_of(path)
    manifest = json.load(open(os.path.join(final_dir, "manifest.json")))
    if context.store.edited():
        raise ValueError("a starting edit can only be loaded into a run without edits")
    if not manifest["tensors"]:
        raise ValueError(f"the exported edit in {final_dir} is empty")
    archive = np.load(os.path.join(final_dir, "edit.npz"))
    for tensor in manifest["tensors"]:
        base_hash = stnp.sha256_bits(stnp.bf16_bits(context.base.f32(tensor["name"])))
        if base_hash != tensor["base_sha256"]:
            raise ValueError(f"the starting edit was made for different base weights ({tensor['name']})")
    for tensor in manifest["tensors"]:
        context.store.save_edit(tensor["name"], stnp.bits_to_f32(archive[tensor["key"]]))
    if context.store.state_hash() != manifest["state_hash"]:
        raise ValueError("the loaded starting edit does not hash to its manifest")
    record = {"source": final_dir, "state_hash": manifest["state_hash"], "tensors": context.store.edited()}
    context.record_audit("start_edit", **record)
    context.record_audit("edit_hash", state_hash=context.store.state_hash(), edited=context.store.edited())
    context.save_state()
    return record
