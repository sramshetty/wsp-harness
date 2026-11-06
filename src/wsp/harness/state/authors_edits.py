"""Replay the authors' final edits through our edit store: does our store accept the same edits and reproduce the same
tensors? Their repository (`lm_understand-logs`) is read, never copied; see `scripts/replay_authors_edits.py`."""

import json
import os
import sys
from typing import Any

import numpy as np

from wsp.harness.kernel.runtime import stnp
from wsp.harness.state.edits import BaseWeights, EditRefused, EditStore

RUNS = ("g05b", "g10b", "g25b", "g50b")


def reference_dir() -> str:
    """The authors' Gemma follow-up logs, next to this repository."""
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(here, "../../../../../lm_understand-logs/exp8_math"))


def replay_run(run: str, base_path: str, work_dir: str, reference: str | None = None) -> list[dict[str, Any]]:
    """Propose each tensor of one of the authors' final edits to a fresh EditStore and compare with their manifest.

    Args:
        run: the authors' run name (for example "g25b").
        base_path: model.safetensors of the unedited model (the revision the authors used).
        work_dir: an empty folder for the store's files.
        reference: the authors' exp8_math folder (default: next to this repository).

    Returns:
        One row per edited tensor: whether our guard accepted it (and the refusal if not), and whether our base hash,
        edited hash and changed-entry count equal the ones recorded in their manifest.
    """
    reference = reference or reference_dir()
    sys.path.insert(0, os.path.join(reference, "code"))
    import apply_edit  # the authors' code (MIT): rebuilds an edited tensor from their edit files
    import st_numpy

    edit_dir = os.path.join(reference, "gemma_followup", "runs", run, "edit")
    manifest = json.load(open(os.path.join(edit_dir, "manifest.json")))
    archive = np.load(os.path.join(edit_dir, "edit.npz"))
    theirs = st_numpy.load(base_path, [tensor["name"] for tensor in manifest["tensors"]])
    store = EditStore(BaseWeights(base_path), os.path.join(work_dir, "edits"))
    rows: list[dict[str, Any]] = []
    for index, tensor in enumerate(manifest["tensors"]):
        edited_bits = apply_edit.rebuild(theirs[tensor["name"]][1], tensor, archive, index)
        row: dict[str, Any] = {"run": run, "tensor": tensor["name"], "form": tensor["form"]}
        try:
            store.save_edit(tensor["name"], stnp.bits_to_f32(edited_bits))
            row["accepted"] = True
        except EditRefused as refusal:
            row.update(accepted=False, refusal=str(refusal))
        rows.append(row)
    exported = {entry["name"]: entry for entry in store.export_final(os.path.join(work_dir, "final"))["tensors"]}
    for row, tensor in zip(rows, manifest["tensors"]):
        ours = exported.get(row["tensor"])
        row["base_hash_equal"] = bool(ours and ours["base_sha256"] == tensor["base_sha256"])
        row["edited_hash_equal"] = bool(ours and ours["edited_sha256"] == tensor["edited_sha256"])
        row["changed_entries_ours"] = ours["changed_entries"] if ours else None
        row["changed_entries_theirs"] = tensor["changed_entries"]
    return rows
