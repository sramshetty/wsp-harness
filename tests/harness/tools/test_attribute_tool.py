"""The `attribute` tool's side of the contract: what it refuses for free, what it charges and what it passes on. The
estimates themselves are tested on the real model in `tests/harness/service/test_attribute.py`."""

import json
import os

import pytest
from fakes import FakeService

from wsp.harness.audit.run_audit import audit_run
from wsp.harness.setup import build_run
from wsp.harness.tools import AttributeTool, PythonTool, dispatch

WHY = "x " * 20
DOWN = "model.layers.0.mlp.down_proj.weight"


class AttributingService(FakeService):
    """The fake service plus an `attribute` that records what it was asked."""

    def __init__(self):
        super().__init__()
        self.asked = []

    def attribute(self, request, store, out_dir):
        self.asked.append(request)
        os.makedirs(out_dir, exist_ok=True)
        return {"ok": True, "type": "attribute", "entries_kept": 0, "top": []}


@pytest.fixture
def attribute_run(tmp_path, model_dir):
    (tmp_path / "data").mkdir(exist_ok=True)
    context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        AttributingService(),
        budget=3,
        dev_ids=["d1", "d2"],
        tools=[PythonTool(), AttributeTool()],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )
    yield context
    context.close()


def call(context, **arguments):
    return dispatch(context, "attribute", {**arguments, "explanation": WHY}).text


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"problems": ["heldout:1"]}, "not in the practice set"),
        ({"problems": ["d1", "d1"]}, "twice"),
        ({"problems": ["d1"], "top": 0}, '"top"'),
        ({"problems": ["d1"], "top": True}, '"top"'),
        ({"problems": ["d1"], "tensors": ["model.layers.0.self_attn.o_proj.weight"]}, "not an MLP weight"),
        ({"problems": ["d1"], "tensors": ["model.layers.7.mlp.up_proj.weight"]}, "not an MLP weight"),
        ({"problems": ["d1"], "neurons": ["L18.0"]}, "not a neuron label"),
        ({"problems": ["d1"], "neurons": ["L0.2048"]}, "not a neuron label"),
        ({"problems": ["d1"], "neurons": ["6.633"]}, "not a neuron label"),
    ],
)
def test_malformed_requests_and_hidden_ids_are_refused_free(attribute_run, arguments, message):
    # Pins: bad ids, sizes, tensors and neuron labels are refused before the service runs and cost nothing.
    result = call(attribute_run, **arguments)
    assert result.startswith("Refused (free)") and message in result
    assert attribute_run.ledger.used == 0 and attribute_run.service.asked == []


def test_a_valid_call_is_charged_once_and_passes_the_normalized_request(attribute_run):
    # Pins: a valid call costs one call, names its results folder, and passes deduplicated, sorted restrictions.
    result = json.loads(
        call(attribute_run, problems=["d2", "d1"], top=8, tensors=[DOWN, DOWN], neurons=["L0.3", "L0.1"])
    )
    assert result["files_dir"] == "/work/attribute_1" and attribute_run.ledger.used == 1
    assert attribute_run.service.asked == [
        {"type": "attribute", "problems": ["d2", "d1"], "top": 8, "tensors": [DOWN], "neurons": ["L0.1", "L0.3"]}
    ]


def test_the_run_audit_accepts_attribute_records(attribute_run):
    # Pins: a run that used attribute audits clean, its calls counted with the ledger.
    call(attribute_run, problems=["d1"], top=8)
    attribute_run.finish()
    report = audit_run(attribute_run.dir)
    assert report["ok"], report["issues"]
    assert report["info"]["passes"] == 1
