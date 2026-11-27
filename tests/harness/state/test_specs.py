"""Tests for sparse edit specs: their rules, their absolute meaning, and saving them all or nothing. Each test says what
it pins."""

import os

import numpy as np
import pytest

from wsp.harness.kernel.edit_bridge import EditBridge
from wsp.harness.state import specs
from wsp.harness.state.edits import BaseWeights, EditRefused, EditStore

DOWN = "model.layers.0.mlp.down_proj.weight"  # (4, 6)
DOWN1 = "model.layers.1.mlp.down_proj.weight"
NORM = "model.norm.weight"  # (4,), protected
SHAPES = {DOWN: (4, 6), DOWN1: (4, 6), NORM: (4,)}


@pytest.fixture
def store(model_dir, tmp_path):
    return EditStore(BaseWeights(os.path.join(model_dir, "model.safetensors")), str(tmp_path / "edits"))


@pytest.mark.parametrize(
    "spec, message",
    [
        ([], "non-empty list"),
        ([{"tensor": "nope", "columns": [0], "factor": 0}], "unknown tensor"),
        ([{"tensor": DOWN, "columns": [6], "factor": 0}], r"\[0, 6\)"),
        ([{"tensor": DOWN, "rows": [-1], "factor": 0}], r"\[0, 4\)"),
        ([{"tensor": DOWN, "entries": [True], "factor": 0}], "integers"),
        ([{"tensor": DOWN, "entries": [1.0], "factor": 0}], "integers"),
        ([{"tensor": DOWN, "entries": [1, 1], "factor": 0}], "twice"),
        ([{"tensor": DOWN, "columns": [0], "factor": float("nan")}], "finite"),
        ([{"tensor": DOWN, "columns": [0], "factor": True}], "finite"),
        ([{"tensor": DOWN, "columns": [0], "rows": [0], "factor": 0}], "exactly one"),
        ([{"tensor": DOWN, "columns": [0], "factor": 0, "scale": 2}], "exactly one"),
        ([{"tensor": DOWN, "columns": [0]}], "exactly one"),
        ([{"tensor": DOWN, "columns": [0], "factor": 10**400}], "finite"),
        ([{"tensor": NORM, "rows": [0], "factor": 0}], "2-D"),
        ([{"tensor": DOWN, "columns": [1], "factor": 0}, {"tensor": DOWN, "entries": [7], "factor": 2}], "same entry"),
    ],
)
def test_malformed_specs_are_refused_with_a_message(spec, message):
    # Pins each validation rule of a spec (indices, duplicates, factor, selectors, 1-D rows, overlapping pieces).
    with pytest.raises(specs.SpecError, match=message):
        specs.flat_positions(spec, SHAPES)


def test_a_spec_larger_than_the_cap_is_refused(monkeypatch):
    # Pins: the number of entries one spec sets is capped.
    monkeypatch.setattr(specs, "MAX_SPEC_ENTRIES", 5)
    with pytest.raises(specs.SpecError, match="more than"):
        specs.flat_positions([{"tensor": DOWN, "columns": [0, 1], "factor": 0}], SHAPES)


def test_rows_columns_and_entries_select_the_right_flat_positions():
    # Pins the selector geometry: a row of a (4, 6) tensor is 6 consecutive entries, a column every 6th entry.
    positions = specs.flat_positions(
        [
            {"tensor": DOWN, "rows": [1], "factor": 0},
            {"tensor": DOWN1, "columns": [0], "factor": 2},
            {"tensor": DOWN1, "entries": [5], "factor": -1},
        ],
        SHAPES,
    )
    assert positions[DOWN][0][0].tolist() == [6, 7, 8, 9, 10, 11]
    (column, factor), (entry, _) = positions[DOWN1]
    assert column.tolist() == [0, 6, 12, 18] and factor == 2.0 and entry.tolist() == [5]


def test_realize_sets_original_times_factor_and_keeps_every_other_entry_as_currently_edited(store):
    # Pins absolute specs: original x factor where named, the current edit elsewhere, and idempotent re-realizing.
    original = store.base.f32(DOWN)
    current = original.copy()
    current[3, 5] += 1.0
    store.save_edit(DOWN, current)
    spec = [{"tensor": DOWN, "columns": [2], "factor": 0.5}]
    tensor = store.realize_spec(spec)[DOWN]
    assert np.allclose(tensor[:, 2], original[:, 2] * 0.5)
    assert tensor[3, 5] == store.load(DOWN)[3, 5]
    store.save_many({DOWN: tensor})
    assert store.realize_spec(spec) == {}  # realizing the saved spec again changes nothing


def test_check_applies_the_guard_without_storing_anything(store):
    # Pins: check() refuses what save_edit refuses but stores nothing when it accepts.
    tensor = store.base.f32(DOWN).copy()
    tensor[0, 0] = 9.0
    store.check(DOWN, tensor)
    assert store.edited() == []
    with pytest.raises(EditRefused, match="multiplied by a constant"):
        store.check(DOWN, store.base.f32(DOWN) * 2)


def test_save_many_stores_all_tensors_or_none(store):
    # Pins atomicity: when one tensor is refused (here the protected final norm), no tensor is stored.
    good = store.base.f32(DOWN).copy()
    good[0, 0] = 9.0
    with pytest.raises(EditRefused, match="not allowed"):
        store.save_many({DOWN: good, NORM: np.zeros(4, np.float32)})
    assert store.edited() == []
    store.save_many({DOWN: good})
    assert store.edited() == [DOWN]


def test_save_many_drops_the_edit_of_a_tensor_restored_to_the_original(store):
    # Pins: a spec that returns a tensor to its original values removes its edit instead of storing an empty one.
    edited = store.base.f32(DOWN).copy()
    edited[:, 1] = 0.0
    store.save_edit(DOWN, edited)
    store.save_many({DOWN: store.base.f32(DOWN)})
    assert store.edited() == []


def test_save_spec_through_the_bridge_saves_the_realized_tensors_and_refuses_bad_specs_whole(store, tmp_path):
    # Pins the RPC: the parent realizes and saves a spec; a malformed or protected spec is refused whole.
    bridge = EditBridge(store, str(tmp_path))
    reply = bridge(
        {
            "method": "save_spec",
            "spec": [{"tensor": DOWN, "columns": [0], "factor": 0}, {"tensor": DOWN1, "rows": [2], "factor": 1.5}],
        }
    )
    assert store.edited() == [DOWN, DOWN1] and reply["state_hash"] == store.state_hash()
    assert np.all(store.load(DOWN)[:, 0] == 0)
    for bad in ([{"tensor": DOWN, "columns": [99], "factor": 0}], [{"tensor": NORM, "entries": [0], "factor": 0}]):
        before = store.state_hash()
        with pytest.raises(EditRefused):
            bridge({"method": "save_spec", "spec": [{"tensor": DOWN1, "rows": [0], "factor": 0}, *bad]})
        assert store.state_hash() == before


def test_save_spec_keeps_the_current_edit_of_the_entries_it_does_not_name(store, tmp_path):
    # Pins: save_spec realizes on top of the current edit, so an earlier change to other entries of a tensor survives.
    earlier = store.base.f32(DOWN).copy()
    earlier[:, 3] = 7.0
    store.save_edit(DOWN, earlier)
    EditBridge(store, str(tmp_path))({"method": "save_spec", "spec": [{"tensor": DOWN, "columns": [0], "factor": 0}]})
    assert np.all(store.load(DOWN)[:, 3] == 7.0) and np.all(store.load(DOWN)[:, 0] == 0)


def test_a_whole_tensor_rescale_built_from_pieces_is_refused_and_a_protected_tensor_is_never_loaded(store, monkeypatch):
    # Pins: the guard sees the combined tensor (every row x 0.5 is a rescale), and protected names fail before loading.
    with pytest.raises(EditRefused, match="multiplied by a constant"):
        store.realize_spec([{"tensor": DOWN, "rows": [0, 1, 2, 3], "factor": 0.5}])
    loaded = []
    real_load = store.base.f32
    monkeypatch.setattr(store.base, "f32", lambda name: loaded.append(name) or real_load(name))
    with pytest.raises(EditRefused, match="not allowed"):
        store.realize_spec(
            [{"tensor": DOWN, "columns": [0], "factor": 0}, {"tensor": NORM, "entries": [0], "factor": 0}]
        )
    assert loaded == []


def test_save_spec_refuses_a_spec_that_is_missing_changes_nothing_or_holds_a_refused_tensor(store, tmp_path):
    # Pins: a missing spec, a no-op spec and a spec with one guard-refused tensor are refused and store nothing.
    bridge = EditBridge(store, str(tmp_path))
    rescale = {"tensor": DOWN1, "rows": [0, 1, 2, 3], "factor": 2}
    for spec in (
        None,
        [{"tensor": DOWN, "columns": [0], "factor": 1}],
        [{"tensor": DOWN, "columns": [0], "factor": 0}, rescale],
    ):
        with pytest.raises(EditRefused):
            bridge({"method": "save_spec", "spec": spec})
        assert store.edited() == []


def test_save_spec_that_returns_a_tensor_to_its_original_values_drops_its_edit(store, tmp_path):
    # Pins: setting every edited entry back to original x 1 is accepted and removes the edit (not refused as a no-op).
    earlier = store.base.f32(DOWN).copy()
    earlier[:, 3] = 7.0
    store.save_edit(DOWN, earlier)
    reply = EditBridge(store, str(tmp_path))(
        {"method": "save_spec", "spec": [{"tensor": DOWN, "columns": [3], "factor": 1}]}
    )
    assert store.edited() == [] and reply["tensors"][0]["changed_entries"] == 0
