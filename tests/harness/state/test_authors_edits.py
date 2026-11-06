"""The authors' four final Gemma edits through our edit store. Skipped when their repository or the model is absent."""

import os

import pytest

from wsp import model as wsp_model
from wsp.harness.state.authors_edits import RUNS, reference_dir, replay_run


@pytest.fixture(scope="module")
def base_path():
    reference = reference_dir()
    if not os.path.isdir(os.path.join(reference, "gemma_followup", "runs")):
        pytest.skip("the authors' logs (../lm_understand-logs) are not next to this repository")
    try:
        return os.path.join(wsp_model.ensure_model(), "model.safetensors")
    except Exception:  # noqa: BLE001 - no cached model or no network: nothing to compare against
        pytest.skip("the Gemma weights are not cached")


@pytest.mark.parametrize("run", RUNS)
def test_our_store_accepts_each_authors_edit_and_reproduces_their_tensors(run, base_path, tmp_path):
    # Pins: every tensor of their final edit passes our guard and our hashes and changed-entry counts equal theirs.
    rows = replay_run(run, base_path, str(tmp_path))
    assert rows and all(row["accepted"] for row in rows), [row for row in rows if not row["accepted"]]
    assert all(row["base_hash_equal"] and row["edited_hash_equal"] for row in rows)
    assert all(row["changed_entries_ours"] == row["changed_entries_theirs"] for row in rows)
