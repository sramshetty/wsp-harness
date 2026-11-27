"""The `screen` tool's side of the contract: what it refuses for free, what it charges, and what it passes to the
service. The measuring itself is tested on the real model in `tests/harness/service/test_screen.py`."""

import json
import os

import pytest
from fakes import FakeService

from wsp.harness.audit.run_audit import audit_run
from wsp.harness.setup import build_run
from wsp.harness.tools import PythonTool, ScreenTool, dispatch
from wsp.harness.tools import screen as screen_tool

WHY = "x " * 20
DOWN = "model.layers.0.mlp.down_proj.weight"  # [4, 6]
GOOD = [{"name": "a", "spec": [{"tensor": DOWN, "columns": [0], "factor": 0}]}]


class ScreeningService(FakeService):
    """The fake service plus a `screen` that records what it was asked."""

    def __init__(self):
        super().__init__()
        self.screened = []

    def screen(self, request, store, out_dir):
        self.screened.append(request)
        if request["problems"] == ["d2"]:
            raise RuntimeError("the GPU ran out of memory")
        os.makedirs(out_dir, exist_ok=True)
        return {"ok": True, "type": "screen", "base": {"problems": len(request["problems"])}}


@pytest.fixture
def screen_run(tmp_path, model_dir):
    (tmp_path / "data").mkdir(exist_ok=True)
    context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        ScreeningService(),
        budget=3,
        dev_ids=["d1", "d2"],
        tools=[PythonTool(), ScreenTool()],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )
    yield context
    context.close()


def call(context, **arguments):
    return dispatch(context, "screen", {**arguments, "explanation": WHY}).text


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"candidates": [], "problems": ["d1"]}, "list of 1 to"),
        ({"candidates": [{"name": "a"}], "problems": ["d1"]}, "each candidate"),
        ({"candidates": GOOD + GOOD, "problems": ["d1"]}, "distinct"),
        (
            {
                "candidates": [{"name": "a", "spec": [{"tensor": DOWN, "columns": [9], "factor": 0}]}],
                "problems": ["d1"],
            },
            "candidate 'a'",
        ),
        ({"candidates": GOOD, "problems": ["heldout:1"]}, "not in the practice set"),
        ({"candidates": GOOD, "problems": ["d1"], "validate_on": ["d2"]}, "goes with"),
        ({"candidates": GOOD, "problems": ["d1"], "greedy": {"steps": 0, "max_group_loss": 1}}, "steps"),
        ({"candidates": GOOD, "problems": ["d1"], "greedy": {"steps": 2, "max_group_loss": -1}}, "non-negative"),
        (
            {
                "candidates": GOOD,
                "problems": ["d1"],
                "greedy": {"steps": 2, "max_group_loss": 1},
                "validate_on": ["heldout:1"],
            },
            "not in the practice set",
        ),
        ({"candidates": "/etc/passwd", "problems": ["d1"]}, "under /work/ or /data/"),
        ({"candidates": "/data/../run/ledger.json", "problems": ["d1"]}, "does not exist under /data"),
        ({"candidates": GOOD, "problems": ["d1", "d1"]}, "twice"),
        (
            {
                "candidates": GOOD,
                "problems": ["d1"],
                "greedy": {"steps": 1, "max_group_loss": 1},
                "validate_on": ["d1"],
            },
            "must not share",
        ),
        (
            {
                "candidates": [{"name": "n", "spec": [{"tensor": "model.norm.weight", "entries": [0], "factor": 0}]}],
                "problems": ["d1"],
            },
            "may not be edited",
        ),
        ({"candidates": GOOD, "problems": ["d1"], "greedy": {"steps": 1, "max_group_loss": 10**400}}, "non-negative"),
    ],
)
def test_malformed_requests_and_hidden_ids_are_refused_free(screen_run, arguments, message):
    # Pins: malformed requests and ids outside the practice set (problems or validate_on) are refused free.
    result = call(screen_run, **arguments)
    assert result.startswith("Refused (free)") and message in result
    assert screen_run.ledger.used == 0 and screen_run.service.screened == []


def test_the_size_cap_counts_candidates_problems_and_greedy_steps(screen_run, monkeypatch):
    # Pins: candidates x problems (x steps, plus the validation rows, with greedy) may not exceed MAX_ROWS.
    monkeypatch.setattr(screen_tool, "MAX_ROWS", 4)
    assert not call(screen_run, candidates=GOOD, problems=["d1", "d2"]).startswith("Refused")
    two = GOOD + [{"name": "b", "spec": GOOD[0]["spec"]}]
    greedy = {"steps": 2, "max_group_loss": 1}  # 2 candidates x 1 problem x 2 steps + 2 steps x 1 validation = 6
    assert "the limit is 4" in call(screen_run, candidates=two, problems=["d1"], greedy=greedy, validate_on=["d2"])


def test_a_valid_call_is_charged_once_reads_candidates_from_work_and_reports_its_files(screen_run):
    # Pins: candidates may come from a /work file; a measured call costs one call and names its results folder.
    work = os.path.join(screen_run.dir, "work")
    os.makedirs(work, exist_ok=True)
    json.dump(GOOD, open(os.path.join(work, "candidates.json"), "w"))
    result = json.loads(call(screen_run, candidates="/work/candidates.json", problems=["d1"]))
    assert result["files_dir"] == "/work/screen_1" and screen_run.ledger.used == 1
    assert screen_run.service.screened[0]["candidates"] == GOOD


def test_candidates_may_come_from_the_read_only_data_package(screen_run):
    # Pins: a /data path is read from the run's data package, like a /work path from the work folder.
    maps = os.path.join(screen_run.kernel.spec.data_dir, "communities", "m")
    os.makedirs(maps)
    json.dump(GOOD, open(os.path.join(maps, "candidates.json"), "w"))
    json.loads(call(screen_run, candidates="/data/communities/m/candidates.json", problems=["d1"]))
    assert screen_run.service.screened[0]["candidates"] == GOOD


def test_a_failed_call_costs_nothing_and_can_be_retried(screen_run):
    # Pins: when the service fails, the call is not charged and the same request is not refused as a repeat.
    assert "NOT counted" in call(screen_run, candidates=GOOD, problems=["d2"]) and screen_run.ledger.used == 0
    assert "NOT counted" in call(screen_run, candidates=GOOD, problems=["d2"]) and len(screen_run.service.screened) == 2


def test_the_run_audit_accepts_screen_records(screen_run):
    # Pins: a run that used screen audits clean, its calls counted with the ledger.
    call(screen_run, candidates=GOOD, problems=["d1"])
    screen_run.finish()
    report = audit_run(screen_run.dir)
    assert report["ok"], report["issues"]
    assert report["info"]["passes"] == 1
