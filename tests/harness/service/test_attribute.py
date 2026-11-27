"""`attribute` on the real model (skipped without a GPU or the cached model). Each test says what it pins."""

import copy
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
from wsp.harness.setup import datapkg  # noqa: E402
from wsp.harness.state import specs  # noqa: E402
from wsp.harness.state.edits import BaseWeights, EditStore  # noqa: E402
from wsp.synth import data as synth_data  # noqa: E402


@pytest.fixture(scope="module")
def items():
    return datapkg.stratified(synth_data.load("v1", "dev"), 30, seed=2)


@pytest.fixture(scope="module")
def service(items):
    return hf_service.HFService(items, batch_size=16, log=lambda *_: None)


@pytest.fixture
def store(tmp_path):
    return EditStore(BaseWeights(BASE_PATH), str(tmp_path / "edits"))


def test_estimates_are_sorted_restricted_to_the_neurons_and_written_as_screen_candidates(
    service, items, store, tmp_path
):
    # Pins: the top entries are sorted by estimate, lie in the named neurons' rows or columns, and the candidates parse.
    request = {
        "type": "attribute",
        "problems": [item["id"] for item in items],
        "top": 64,
        "neurons": ["L3.735", "L6.633"],
    }
    result = service.attribute(request, store, str(tmp_path / "a"))
    top = json.load(open(tmp_path / "a" / "top.json"))
    assert result["entries_kept"] == len(top) == 64
    assert [row["estimate"] for row in top] == sorted((row["estimate"] for row in top), reverse=True)
    for row in top:
        layer, projection = int(row["tensor"].split(".")[2]), row["tensor"].split(".")[4]
        rows, columns = store.base.shape(row["tensor"])
        neuron = row["entry"] % columns if projection == "down_proj" else row["entry"] // columns
        assert (layer, neuron) in {(3, 735), (6, 633)}
    candidates = json.load(open(tmp_path / "a" / "candidates.json"))
    for candidate in candidates:
        specs.flat_positions(candidate["spec"], store.base.shapes)
    assert not any(param.requires_grad for param in service.edit.parameters())


def test_the_estimate_is_the_derivative_a_small_scaling_measured_in_float32_follows(service, items, store, tmp_path):
    # Pins the gradient: scaling an entry by (1 - eps) moves the objective by eps x its estimate, to first order.
    request = {"type": "attribute", "problems": [item["id"] for item in items], "top": 3}
    eps = 0.01
    for row in service.attribute(request, store, str(tmp_path / "a"))["top"]:
        model = copy.deepcopy(service.edit).float()
        before = objective(model, service, items)
        with torch.no_grad():
            dict(model.named_parameters())[row["tensor"]].view(-1)[row["entry"]] *= 1 - eps
        change = objective(model, service, items) - before
        assert abs(change - eps * row["estimate"]) < 0.25 * eps * abs(row["estimate"]), (row, change)


def objective(model, service, items):
    """The attribute objective of `model`, evaluated directly one problem at a time."""
    from wsp.harness.interp import attribution, encoding

    by_operation = {}
    for problem in encoding.encode_all(service.tok, items):
        by_operation.setdefault(problem["item"]["op"], []).append(problem)
    means = []
    for problems in by_operation.values():
        values = []
        for problem in problems:
            ids = torch.tensor([problem["ids"]], device=service.device)
            with torch.inference_mode():
                hidden = model.model(input_ids=ids).last_hidden_state[0]
                log_probs = torch.log_softmax(model.lm_head(hidden[problem["positions"]]).float(), -1)
            targets = torch.tensor([problem["ids"][p + 1] for p in problem["positions"]], device=log_probs.device)
            values.append(attribution.unit_objective(log_probs, targets, "margin", 2.0))
        means.append(float(torch.cat(values).mean()))
    return float(np.mean(means))
