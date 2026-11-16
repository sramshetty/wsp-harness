"""Starting a run from an exported edit (a warm start)."""

import json

import numpy as np
import pytest

from fakes import FakeService

from wsp.harness.audit.run_audit import audit_run
from wsp.harness.setup import build_run
from wsp.harness.setup.start_edit import final_dir_of, preload_edit

TENSOR = "model.layers.0.mlp.down_proj.weight"


def new_run(tmp_path, model_dir, name):
    (tmp_path / "data").mkdir(exist_ok=True)
    return build_run(
        str(tmp_path / name),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=2,
        dev_ids=["d1"],
        allow_unsafe_launcher=True,
    )


@pytest.fixture
def finished_run(tmp_path, model_dir):
    """A finished run whose final edit changes one column of one tensor."""
    context = new_run(tmp_path, model_dir, "first")
    edited = context.base.f32(TENSOR).copy()
    edited[:, 2] += 0.5
    context.store.save_edit(TENSOR, edited)
    manifest = context.finish()
    return context, manifest


def test_a_starting_edit_is_stored_exactly_and_recorded(tmp_path, model_dir, finished_run):
    # Pins: the new run holds the same tensors with the same state hash, logged as start_edit, and its audit passes.
    first, manifest = finished_run
    second = new_run(tmp_path, model_dir, "second")
    record = preload_edit(second, first.dir)
    assert second.store.edited() == [TENSOR] and second.store.state_hash() == manifest["state_hash"]
    assert np.array_equal(second.store.load(TENSOR), first.store.load(TENSOR))
    assert record["tensors"] == [TENSOR] and record["source"] == final_dir_of(first.dir)
    kinds = [json.loads(line)["kind"] for line in open(f"{second.dir}/tool_calls.jsonl")]
    assert kinds[-2:] == ["start_edit", "edit_hash"]
    assert second.finish()["state_hash"] == manifest["state_hash"]
    assert audit_run(second.dir)["ok"]


def test_a_starting_edit_is_refused_for_a_run_with_edits_or_other_base_weights(tmp_path, model_dir, finished_run):
    # Pins: no silent overwrite of existing edits, and an edit made for a different checkpoint is not applied.
    first, _ = finished_run
    second = new_run(tmp_path, model_dir, "second")
    preload_edit(second, first.dir)
    with pytest.raises(ValueError, match="without edits"):
        preload_edit(second, first.dir)
    second.close()
    manifest_path = f"{final_dir_of(first.dir)}/manifest.json"
    manifest = json.load(open(manifest_path))
    manifest["tensors"][0]["base_sha256"] = "0" * 64
    json.dump(manifest, open(manifest_path, "w"))
    third = new_run(tmp_path, model_dir, "third")
    with pytest.raises(ValueError, match="different base weights"):
        preload_edit(third, first.dir)
    assert third.store.edited() == []
    third.close()


def test_the_exported_edit_is_found_from_a_run_folder_or_refused(tmp_path, finished_run):
    # Pins: the path may be the final folder or the folder above it; a folder without an export is an error.
    first, _ = finished_run
    assert final_dir_of(first.dir) == final_dir_of(f"{first.dir}/final")
    with pytest.raises(FileNotFoundError):
        final_dir_of(str(tmp_path / "data"))
