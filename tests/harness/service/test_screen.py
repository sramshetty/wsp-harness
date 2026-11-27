"""Tests for `screen` on the real model (skipped without a GPU or the cached model): its measure agrees with the
evaluator's, the measured edit is the edit `save_spec` stores, and the edited copy is always restored. Each test says
what it pins."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from wsp import model as wsp_model  # noqa: E402

if wsp_model.default_device() == "cpu":
    pytest.skip("no GPU (CUDA or MPS)", allow_module_level=True)
try:
    BASE_PATH = os.path.join(wsp_model.ensure_model(), "model.safetensors")
except Exception as error:  # noqa: BLE001
    pytest.skip(f"model not available: {error}", allow_module_level=True)

from wsp.harness.service import hf as hf_service  # noqa: E402
from wsp.harness.service import screen  # noqa: E402
from wsp.harness.setup import datapkg  # noqa: E402
from wsp.harness.state.edits import BaseWeights, EditStore  # noqa: E402
from wsp.synth import data as synth_data, score as synth_score  # noqa: E402

DOWN10 = "model.layers.10.mlp.down_proj.weight"
UP4 = "model.layers.4.mlp.up_proj.weight"
LAYER17 = "model.layers.17.mlp.down_proj.weight"


@pytest.fixture(scope="module")
def items():
    return datapkg.stratified(synth_data.load("v1", "dev"), 48, seed=1)


@pytest.fixture(scope="module")
def service(items):
    return hf_service.HFService(items, batch_size=16, log=lambda *_: None)


@pytest.fixture
def store(tmp_path):
    store = EditStore(BaseWeights(BASE_PATH), str(tmp_path / "edits"))
    weights = store.base.f32(LAYER17).copy()
    weights[:, :4] = 0.0  # an existing edit the candidates are measured on top of
    store.save_edit(LAYER17, weights)
    return store


def request(items, candidates, **extra):
    return {"type": "screen", "candidates": candidates, "problems": [item["id"] for item in items], **extra}


def candidate(name, spec):
    return {"name": name, "spec": spec}


def every_tensor_matches(service, store):
    return service.matches(store, [name for name, _ in service.edit.named_parameters()])


def test_the_measure_equals_the_evaluators_teacher_forced_scores_on_the_same_batches(service, items):
    # Pins: screen's measure is the evaluator's teacher-forced computation (compared one problem per batch).
    subset = items[:16]
    measured = screen.measure(service, service.orig, subset, batch_tokens=1)
    reference = synth_score.teacher_forced(service.orig, service.tok, subset, batch_size=1, log=lambda *_: None)
    assert np.allclose(measured["answer_logprob"], [row["answer_logprob"] for row in reference], atol=1e-4)
    assert measured["exact"].tolist() == [float(row["tf_exact"]) for row in reference]


def test_a_screened_candidate_is_measured_exactly_as_save_spec_stores_it_and_the_copy_is_restored(
    service, items, store, tmp_path
):
    # Pins: screen's numbers for a spec are those of the weights save_spec stores; the copy is restored after.
    spec = [
        {"tensor": DOWN10, "columns": [5, 77], "factor": 0},
        {"tensor": UP4, "entries": [735 * 640 + 97], "factor": 0.5},
    ]
    result = screen.run_screen(service, request(items, [candidate("a", spec)]), store, str(tmp_path / "screen"))
    assert every_tensor_matches(service, store)
    reported = result["top"][0]["exact_points"]
    tensors = store.realize_spec(spec)
    before = screen.measure(service, service.edit, items)
    store.save_many(tensors)
    assert all(np.array_equal(store.edits[name], tensor) for name, tensor in tensors.items())
    service.sync(store)
    after = screen.measure(service, service.edit, items)
    assert reported == screen.paired(after["exact"], before["exact"], 100.0)


def test_a_failure_while_measuring_still_restores_the_edited_copy(service, items, store, tmp_path, monkeypatch):
    # Pins: an error in the middle of a candidate (here the measurement) never leaves the candidate in the model.
    real_measure, calls = screen.measure, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        return real_measure(*args, **kwargs)

    monkeypatch.setattr(screen, "measure", failing)
    spec = [{"tensor": DOWN10, "columns": [1], "factor": 0}]
    with pytest.raises(RuntimeError, match="out of memory"):
        screen.run_screen(service, request(items, [candidate("a", spec)]), store, str(tmp_path / "screen"))
    assert every_tensor_matches(service, store)


def test_a_revert_that_does_not_restore_the_copy_resets_it_and_fails_loudly(service, items, store, monkeypatch):
    # Pins: a revert that leaves a touched tensor off the store resets the copy and fails instead of reporting.
    tensors = store.realize_spec([{"tensor": DOWN10, "columns": [2], "factor": 0}])
    service.sync(store)
    real_sync, broken = service.sync, {"on": False}
    monkeypatch.setattr(service, "sync", lambda current: None if broken["on"] else real_sync(current))
    with pytest.raises(RuntimeError, match="did not match"):
        with service.applied(store, tensors):
            broken["on"] = True
    monkeypatch.undo()
    assert service.poisoned  # the reset ran with the broken sync, so the copy is still off the store
    service.reset(store)
    assert not service.poisoned and every_tensor_matches(service, store)


def test_refused_and_empty_candidates_are_reported_and_skipped(service, items, store, tmp_path):
    # Pins: a candidate the guard refuses (the final norm) and one that changes nothing are listed, not measured.
    candidates = [
        candidate("norm", [{"tensor": "model.norm.weight", "entries": [0], "factor": 0}]),
        candidate("same", [{"tensor": DOWN10, "columns": [3], "factor": 1}]),
        candidate("real", [{"tensor": DOWN10, "columns": [3], "factor": 0}]),
    ]
    result = screen.run_screen(service, request(items, candidates), store, str(tmp_path / "screen"))
    assert result["measured"] == 1 and set(result["skipped"]) == {"norm", "same"}
    assert "not allowed" in result["skipped"]["norm"] and "nothing" in result["skipped"]["same"]
    assert every_tensor_matches(service, store)


def test_greedy_stacks_gains_reports_validation_and_writes_the_stack_spec(service, items, store, tmp_path):
    # Pins greedy: rising pooled gains, validation per step, and the written stack is the added specs in order.
    pool = [candidate(f"c{column}", [{"tensor": DOWN10, "columns": [column], "factor": 0}]) for column in range(6)]
    half = len(items) // 2
    result = screen.run_screen(
        service,
        {
            **request(items[:half], pool),
            "greedy": {"steps": 3, "max_group_loss": 100.0},
            "validate_on": [item["id"] for item in items[half:]],
        },
        store,
        str(tmp_path / "screen"),
    )
    steps = result["greedy_steps"]
    gains = [step["exact_points"][0] for step in steps]
    assert gains == sorted(gains) and all(gain > 0 for gain in gains)
    assert all("validation_exact_points" in step for step in steps)
    written = json.load(open(tmp_path / "screen" / "results.json"))
    added = [step["added"] for step in written["greedy"]]
    assert written["stack_spec"] == [piece for name in added for piece in pool[int(name[1:])]["spec"]]
    assert every_tensor_matches(service, store)


def test_no_weight_of_either_copy_can_get_a_gradient(service):
    # Pins: both model copies are frozen, so a tool that backpropagates through them can never produce weight gradients.
    assert not any(param.requires_grad for model in (service.orig, service.edit) for param in model.parameters())


def test_a_copy_that_fails_part_way_restores_the_tensors_already_copied(service, store):
    # Pins: if putting a candidate in fails after some tensors were copied, those tensors are restored too.
    tensors = store.realize_spec([{"tensor": DOWN10, "columns": [4], "factor": 0}])
    service.sync(store)
    with pytest.raises(KeyError):
        with service.applied(store, {**tensors, "not.a.tensor": tensors[DOWN10]}):
            pass
    assert every_tensor_matches(service, store)


def test_a_copy_that_cannot_be_restored_stops_the_service_until_a_reset_succeeds(service, store, monkeypatch):
    # Pins: when a reset still leaves the copy off the store, every later sync (and so every edited request) fails.
    monkeypatch.setattr(service, "matches", lambda current, names: False)
    service.reset(store)
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match="stopped"):
        service.sync(store)
    service.reset(store)
    assert not service.poisoned and every_tensor_matches(service, store)
