"""The parent's side of the sandbox's edit RPC: edits come from a file derived from the tensor name, never from a path
the sandbox sends. Each test says what it pins."""

import numpy as np
import pytest

from wsp.harness.kernel.edit_bridge import EditBridge
from wsp.harness.state.edits import BaseWeights, EditRefused, EditStore

DOWN = "model.layers.0.mlp.down_proj.weight"


@pytest.fixture
def bridge(tmp_path, model_dir):
    store = EditStore(BaseWeights(f"{model_dir}/model.safetensors"), str(tmp_path / "edits"))
    proposals = tmp_path / "proposed"
    proposals.mkdir()
    weights = store.base.f32(DOWN).copy()
    weights[:, 0] *= 0.5
    np.save(proposals / f"{DOWN}.npy", weights)
    return EditBridge(store, str(proposals))


def test_a_proposal_is_found_by_name_and_a_path_sent_by_the_sandbox_is_ignored(bridge, tmp_path):
    # Pins: the proposal file is found by tensor name; a path sent by the sandbox is never read.
    decoy = tmp_path / "decoy.npy"
    np.save(decoy, np.zeros((2, 2), np.float32))
    bridge({"method": "save_edit", "name": DOWN, "path": str(decoy)})
    assert bridge.store.edited() == [DOWN]


@pytest.mark.parametrize("bad_name", ["../x", ".hidden", "a/b", 5, None])
def test_a_name_that_could_leave_the_proposal_folder_is_refused(bridge, bad_name):
    # Pins: names with a slash, a leading dot, or a non-string never reach the filesystem.
    with pytest.raises(EditRefused, match="unknown tensor name"):
        bridge({"method": "save_edit", "name": bad_name})
    assert bridge.store.edited() == []


def test_dropping_an_edit_reports_the_new_state_and_an_unknown_method_is_an_error(bridge):
    # Pins: drop_edit returns the dropped name and the new state hash; any other method raises.
    bridge({"method": "save_edit", "name": DOWN})
    reply = bridge({"method": "drop_edit", "name": DOWN})
    assert reply["dropped"] == DOWN and reply["state_hash"] == bridge.store.state_hash() and bridge.store.edited() == []
    with pytest.raises(ValueError, match="unknown rpc"):
        bridge({"method": "format_disk"})
