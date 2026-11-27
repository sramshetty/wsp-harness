"""Tests for the forward-pass ledger. Each test says what it pins."""

import pytest

from wsp.harness.state.ledger import Ledger, Refused

REQ = {"type": "teacher_forced", "model": "original", "texts": ["a"]}


def test_a_pass_is_charged_only_on_commit(tmp_path):
    # Pins: reserve is free; commit charges one unit; fail is free.
    budget_ledger = Ledger(str(tmp_path / "l.json"), 3)
    request_hash = budget_ledger.reserve(REQ, "e0")
    assert budget_ledger.used == 0
    budget_ledger.commit(request_hash)
    assert budget_ledger.used == 1 and budget_ledger.remaining == 2
    other_request_hash = budget_ledger.reserve({**REQ, "texts": ["b"]}, "e0")
    budget_ledger.fail(other_request_hash)
    assert budget_ledger.used == 1 and budget_ledger.s["failed"] == 1


def test_identical_request_with_unchanged_edits_is_refused_free_but_a_changed_edit_is_allowed(tmp_path):
    # Pins the authors' rule: the same request on the same edit state is refused free; after an edit it is new.
    budget_ledger = Ledger(str(tmp_path / "l.json"), 5)
    budget_ledger.commit(budget_ledger.reserve(REQ, "e0"))
    with pytest.raises(Refused, match="identical"):
        budget_ledger.reserve(REQ, "e0")
    assert budget_ledger.used == 1 and budget_ledger.s["refused_identical"] == 1
    budget_ledger.commit(budget_ledger.reserve(REQ, "e1"))
    assert budget_ledger.used == 2


def test_exhausted_budget_refuses_free(tmp_path):
    # Pins: with no passes left, every request is refused without cost and the message says so.
    budget_ledger = Ledger(str(tmp_path / "l.json"), 1)
    budget_ledger.commit(budget_ledger.reserve(REQ, "e0"))
    with pytest.raises(Refused, match="budget is spent"):
        budget_ledger.reserve({**REQ, "texts": ["z"]}, "e0")
    assert budget_ledger.used == 1


def test_ledger_persists_and_resumes_after_a_restart(tmp_path):
    # Pins crash safety: a new Ledger on the same file keeps its count and refusals; a different budget is an error.
    ledger_path = str(tmp_path / "l.json")
    budget_ledger = Ledger(ledger_path, 4)
    budget_ledger.commit(budget_ledger.reserve(REQ, "e0"))
    reloaded_ledger = Ledger(ledger_path, 4)
    assert reloaded_ledger.used == 1 and reloaded_ledger.remaining == 3
    with pytest.raises(Refused):
        reloaded_ledger.reserve(REQ, "e0")
    with pytest.raises(ValueError):
        Ledger(ledger_path, 5)


def test_request_identity_does_not_depend_on_key_order(tmp_path):
    # Pins: reordering a request's keys does not make it a new request.
    budget_ledger = Ledger(str(tmp_path / "l.json"), 5)
    budget_ledger.commit(budget_ledger.reserve({"type": "teacher_forced", "model": "original", "texts": ["a"]}, "e0"))
    with pytest.raises(Refused, match="identical"):
        budget_ledger.reserve({"texts": ["a"], "model": "original", "type": "teacher_forced"}, "e0")


def test_a_ledger_without_a_budget_never_runs_out_but_still_refuses_repeats(tmp_path):
    # Pins: budget None (a time-limited run) counts every call, never refuses for exhaustion, and refuses repeats.
    ledger = Ledger(str(tmp_path / "ledger.json"), None)
    for number in range(200):
        ledger.commit(ledger.reserve({"type": "score", "k": number}, "state"))
    assert ledger.used == 200 and ledger.remaining == float("inf")
    with pytest.raises(Refused, match="identical"):
        ledger.reserve({"type": "score", "k": 0}, "state")
