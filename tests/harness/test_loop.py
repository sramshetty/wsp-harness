"""The run loop with a scripted driver (no SDK, no model): the stop rules, notices and handoffs. Each test says what it
pins."""

import asyncio
import json
import os

import pytest

from wsp.harness.audit.run_audit import audit_run
from wsp.harness.drivers.base import Driver, Outcome
from wsp.harness.drivers.scripted import ScriptedDriver, run_steps
from wsp.harness.loop import run_loop

WHY = (
    "The last result looked reasonable so I will now try the next small step and look at what it changes in the "
    "numbers."
)
TF = {"type": "teacher_forced", "model": "original", "texts": ["some text"], "return": {"token_logprobs": True}}


def run(coro):
    return asyncio.run(coro)


def tool_turn():
    return Outcome(1, True)


def text_turn():
    return Outcome(1, False)


class FakeDriver(Driver):
    """One script per conversation; each entry is (action, Outcome). `action` runs when the query arrives (it may
    use the run's tools like the agent would). Records every prompt and counts opens and closes."""

    def __init__(self, *scripts):
        self.scripts, self.prompts, self.opened, self.closed, self._n = scripts, [], 0, 0, 0

    async def open(self):
        self.opened += 1
        self._n = 0

    async def close(self):
        self.closed += 1

    async def query(self, prompt):
        self.prompts.append(prompt)
        script = self.scripts[min(self.opened, len(self.scripts)) - 1]
        action, outcome = script[min(self._n, len(script) - 1)]
        self._n += 1
        if action:
            action()
        return outcome


def test_the_loop_asks_for_the_final_answer_when_the_budget_is_spent(run_context):
    # Pins the end of a run: after the last pass the loop sends the final-choice prompt once, then stops.
    spend = lambda: run_steps(run_context, [("forward", TF, WHY), ("forward", {**TF, "texts": ["other"]}, WHY)])
    driver = FakeDriver([(spend, tool_turn()), (None, text_turn())])
    summary = run(run_loop(run_context, driver, "TASK"))
    assert summary["ended"] == "final_answer" and run_context.ledger.remaining == 0
    assert driver.prompts[0] == "TASK" and driver.prompts[-1].startswith("All 2 forward passes are used")
    assert summary["assistant_turns"] == 2 and summary["sessions"] == 1


def test_an_agent_that_stops_early_is_nudged_a_limited_number_of_times(run_context):
    # Pins: replying without a tool call does not end the session early, capped so a stuck agent cannot loop forever.
    driver = FakeDriver([(None, text_turn())])
    summary = run(run_loop(run_context, driver, "TASK", nudge_limit=2))
    assert summary["ended"] == "nudge_limit" and summary["nudges"] == 3
    assert sum("still have 2 forward-pass" in prompt for prompt in driver.prompts) == 2


def test_a_tool_using_agent_is_told_to_continue_not_nudged(run_context):
    # Pins: an agent that used a tool during the query gets "Continue.", which is not counted as a nudge.
    driver = FakeDriver([(None, tool_turn()), (None, text_turn())])
    summary = run(run_loop(run_context, driver, "TASK", nudge_limit=0))
    assert driver.prompts[:2] == ["TASK", "Continue."] and summary["nudges"] == 1 and summary["ended"] == "nudge_limit"


def test_a_notice_is_delivered_once_at_its_turn(run_context):
    # Pins pre-registered experimenter notices: appended to the next prompt, exactly once, and logged.
    driver = FakeDriver([(None, tool_turn()) for _ in range(6)] + [(None, text_turn())])
    run(run_loop(run_context, driver, "TASK", nudge_limit=0, notices={2: "A pass costs the same at any size."}))
    assert sum("NOTE FROM THE EXPERIMENTERS: A pass costs the same" in prompt for prompt in driver.prompts) == 1
    assert any(json.loads(line)["kind"] == "notice" for line in open(os.path.join(run_context.dir, "tool_calls.jsonl")))
    run_context.finish()
    assert audit_run(run_context.dir)["ok"]  # a run with a notice is a legitimate run


def test_a_handoff_restarts_the_conversation_with_notes_and_the_edit_state(run_context):
    # Pins the handoff: after N turns a fresh conversation starts with the task, the agent's notes and its edit state.
    open(os.path.join(run_context.dir, "work", "notes.md"), "w").write("MY NOTES: edited layer 17 column 5")
    driver = FakeDriver([(None, tool_turn()) for _ in range(6)], [(None, text_turn())])
    run(run_loop(run_context, driver, "TASK", nudge_limit=0, handoff_after=2))
    assert driver.opened >= 2 and driver.opened == driver.closed
    handoff = [prompt for prompt in driver.prompts if "THIS IS A CONTINUATION" in prompt]
    assert handoff and "MY NOTES: edited layer 17 column 5" in handoff[0] and "Passes used: 0/2" in handoff[0]
    assert handoff[0].startswith("TASK")


def test_hitting_the_per_query_turn_cap_continues_instead_of_ending(run_context):
    # Pins: a capped query gets "Continue." even with no tool call in its last message, never a nudge.
    for used_tool in (True, False):
        driver = FakeDriver([(None, Outcome(1, used_tool, capped=True)), (None, text_turn())])
        summary = run(run_loop(run_context, driver, "TASK", nudge_limit=0))
        assert driver.prompts[:2] == ["TASK", "Continue."] and summary["ended"] == "nudge_limit"


def test_a_failed_query_ends_the_run_and_is_recorded(run_context):
    # Pins: an execution failure ends the run (no endless retries) and the reason is in the summary.
    driver = FakeDriver([(None, Outcome(1, False, failure="result:error_during_execution"))])
    summary = run(run_loop(run_context, driver, "TASK"))
    assert summary["ended"] == "result:error_during_execution" and driver.prompts == ["TASK"]


def test_the_total_turn_cap_ends_the_run(run_context):
    # Pins: a run cannot go on forever: after max_total_turns assistant turns it stops, with the reason recorded.
    driver = FakeDriver([(None, tool_turn())])
    summary = run(run_loop(run_context, driver, "TASK", max_total_turns=3))
    assert summary["ended"] == "max_total_turns" and summary["assistant_turns"] == 3


def test_every_conversation_is_closed_even_if_the_driver_fails(run_context):
    # Pins: a driver that raises still gets closed (the SDK subprocess must not be left running).
    class Boom(FakeDriver):
        async def query(self, prompt):
            raise RuntimeError("the SDK crashed")

    driver = Boom([(None, text_turn())])
    with pytest.raises(RuntimeError, match="the SDK crashed"):
        run(run_loop(run_context, driver, "TASK"))
    assert driver.opened == driver.closed == 1


def test_a_run_under_the_scripted_driver_writes_events_that_pass_the_audit(run_context):
    # Pins: the scripted driver uses the real loop and event format, so a clean run passes the audit's tool check.
    steps = [("python", "x = 40 + 2\nx", WHY), ("forward", TF, WHY), ("forward", {**TF, "texts": ["b"]}, WHY)]
    driver = ScriptedDriver(run_context, [steps])
    summary = run(run_loop(run_context, driver, "TASK", nudge_limit=0))
    run_context.finish()
    events = [json.loads(line) for line in open(os.path.join(run_context.dir, "events.jsonl"))]
    assert events[0]["type"] == "init" and events[0]["tools"] == ["python", "forward_pass"]
    assert summary["ended"] == "final_answer" and driver.prompts[0] == "TASK"
    report = audit_run(run_context.dir)
    assert report["ok"], report["issues"]
    assert report["info"]["tools_used"] == ["forward_pass", "python"]
