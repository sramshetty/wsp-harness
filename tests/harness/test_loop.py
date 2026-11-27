"""The run loop with a scripted driver (no SDK, no model): the stop rules, notices and handoffs. Each test says what it
pins."""

import asyncio
import json
import logging
import os

import pytest

from wsp.harness.audit.run_audit import audit_run
from wsp.harness.drivers.base import Driver, Outcome
from wsp.harness.drivers.scripted import ScriptedDriver, run_steps
from wsp.harness.loop import CLOSING, KEEP_GOING, run_loop
from wsp.harness.tools import dispatch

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


def capped_turn():
    return Outcome(1, True, capped=True)


def test_a_reply_without_a_tool_call_ends_the_run_early(run_context):
    # Pins: the first query that ends with a plain reply is the final report, with budget unspent and no nudge.
    driver = FakeDriver([(None, text_turn())])
    summary = run(run_loop(run_context, driver, "TASK"))
    assert summary == {"sessions": 1, "assistant_turns": 1, "passes_used": 0, "edited": False, "ended": "early_finish"}
    assert driver.prompts == ["TASK"]


def test_a_query_that_used_tools_and_then_replied_ends_the_run(run_context):
    # Pins: what counts is how the query ended (a reply, not the turn cap), not whether it used tools earlier.
    driver = FakeDriver([(None, Outcome(5, True))])
    summary = run(run_loop(run_context, driver, "TASK"))
    assert summary["ended"] == "early_finish" and summary["assistant_turns"] == 5 and driver.prompts == ["TASK"]


def test_the_last_pass_closes_the_session_and_the_reply_ends_the_run(run_context):
    # Pins: spending the whole model-call budget closes the session; the agent's reply then ends the run.
    spend = lambda: run_steps(run_context, [("forward", TF, WHY), ("forward", {**TF, "texts": ["other"]}, WHY)])
    driver = FakeDriver([(spend, text_turn())])
    summary = run(run_loop(run_context, driver, "TASK"))
    assert summary["ended"] == "budget_spent" and summary["passes_used"] == 2 and driver.prompts == ["TASK"]
    assert run_context.closed_reason == "budget_spent"


def test_after_the_last_pass_every_tool_is_refused_and_the_last_result_says_so(run_context):
    # Pins: only the last pass's result announces the closing, and later calls to any tool are refused.
    first = dispatch(run_context, "forward_pass", {"request": TF, "explanation": WHY})
    last = dispatch(run_context, "forward_pass", {"request": {**TF, "texts": ["other"]}, "explanation": WHY})
    assert "session" not in json.loads(first.text) and "last model call" in json.loads(last.text)["session"]
    for name in ("python", "forward_pass", "nope"):
        assert dispatch(run_context, name, {"explanation": WHY}).text.startswith(
            "Refused (not run, not counted): the session"
        )
    assert run_context.state["refused"]["closed"] == 3 and run_context.state["passes"] == 2


def test_a_capped_query_in_a_closed_session_gets_one_closing_prompt(run_context):
    # Pins: if the agent keeps calling refused tools until the per-query cap, one closing prompt asks for the reply.
    spend = lambda: run_steps(run_context, [("forward", TF, WHY), ("forward", {**TF, "texts": ["other"]}, WHY)])
    driver = FakeDriver([(spend, capped_turn()), (None, text_turn())])
    summary = run(run_loop(run_context, driver, "TASK"))
    assert driver.prompts == ["TASK", CLOSING] and summary["ended"] == "budget_spent"


def test_a_notice_is_delivered_once_at_its_turn(run_context):
    # Pins pre-registered experimenter notices: appended to the next prompt, exactly once, and logged.
    driver = FakeDriver([(None, capped_turn()) for _ in range(6)] + [(None, text_turn())])
    run(run_loop(run_context, driver, "TASK", notices={2: "A pass costs the same at any size."}))
    assert sum("NOTE FROM THE EXPERIMENTERS: A pass costs the same" in prompt for prompt in driver.prompts) == 1
    assert any(json.loads(line)["kind"] == "notice" for line in open(os.path.join(run_context.dir, "tool_calls.jsonl")))
    run_context.finish()
    assert audit_run(run_context.dir)["ok"]  # a run with a notice is a legitimate run


def test_a_handoff_restarts_the_conversation_with_notes_and_the_edit_state(run_context):
    # Pins the handoff: after N turns a fresh conversation starts with the task, the agent's notes and its edit state.
    open(os.path.join(run_context.dir, "work", "notes.md"), "w").write("MY NOTES: edited layer 17 column 5")
    driver = FakeDriver([(None, capped_turn()) for _ in range(6)], [(None, text_turn())])
    run(run_loop(run_context, driver, "TASK", handoff_after=2))
    assert driver.opened >= 2 and driver.opened == driver.closed
    handoff = [prompt for prompt in driver.prompts if "THIS IS A CONTINUATION" in prompt]
    assert handoff and "MY NOTES: edited layer 17 column 5" in handoff[0] and "Passes used: 0/2" in handoff[0]
    assert handoff[0].startswith("TASK")


def test_hitting_the_per_query_turn_cap_continues_instead_of_ending(run_context):
    # Pins: a capped query is not a final reply, whatever its last message held: it gets "Continue."
    for used_tool in (True, False):
        driver = FakeDriver([(None, Outcome(1, used_tool, capped=True)), (None, text_turn())])
        summary = run(run_loop(run_context, driver, "TASK"))
        assert driver.prompts == ["TASK", "Continue."] and summary["ended"] == "early_finish"


def test_every_prompt_sent_to_the_agent_is_recorded_as_an_event(run_context):
    # Pins: the transcript holds the user-side prompts too (task, continue, closing), in the order they were sent.
    driver = FakeDriver([(None, capped_turn()), (None, capped_turn()), (None, text_turn())])
    run(run_loop(run_context, driver, "TASK"))
    events = [json.loads(line) for line in open(os.path.join(run_context.dir, "events.jsonl"))]
    assert (
        [event["text"] for event in events if event["type"] == "prompt"]
        == driver.prompts
        == ["TASK"] + ["Continue."] * 2
    )
    assert all(isinstance(event["t"], float) for event in events)  # every event carries a time


def test_a_failed_query_ends_the_run_and_is_recorded(run_context):
    # Pins: an execution failure ends the run (no endless retries) and the reason is in the summary.
    driver = FakeDriver([(None, Outcome(1, False, failure="result:error_during_execution"))])
    summary = run(run_loop(run_context, driver, "TASK"))
    assert summary["ended"] == "result:error_during_execution" and driver.prompts == ["TASK"]


def test_the_turn_cap_closes_the_session(run_context):
    # Pins: after max_turns assistant turns the session closes, one closing prompt is sent and the run ends as turn_cap.
    driver = FakeDriver([(None, capped_turn()), (None, capped_turn()), (None, capped_turn()), (None, text_turn())])
    summary = run(run_loop(run_context, driver, "TASK", max_turns=3))
    assert summary["ended"] == "turn_cap" and driver.prompts[-1] == CLOSING and summary["assistant_turns"] == 4
    assert run_context.closed_reason == "turn_cap"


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
    summary = run(run_loop(run_context, driver, "TASK"))
    run_context.finish()
    events = [json.loads(line) for line in open(os.path.join(run_context.dir, "events.jsonl"))]
    assert events[0]["type"] == "init" and events[0]["tools"] == ["python", "forward_pass"]
    assert summary["ended"] == "budget_spent" and driver.prompts[0] == "TASK"
    report = audit_run(run_context.dir)
    assert report["ok"], report["issues"]
    assert report["info"]["tools_used"] == ["forward_pass", "python"]


def test_the_loop_logs_its_progress_at_info_and_the_prompts_at_debug(run_context, caplog):
    # Pins: run start, each query's end and the run's end are INFO lines; the prompt text is a DEBUG line.
    caplog.set_level(logging.DEBUG, logger="wsp")
    run(run_loop(run_context, FakeDriver([(None, text_turn())]), "TASK"))
    by_level = {level: [r.getMessage() for r in caplog.records if r.levelno == level] for level in (10, 20, 40)}
    assert any("run starts" in m for m in by_level[20]) and any("query ended: 1 turns" in m for m in by_level[20])
    assert any("run ended: early_finish" in m for m in by_level[20])
    assert any(m.startswith("prompt to the agent") and "TASK" in m for m in by_level[10]) and not by_level[40]


def test_a_failed_query_is_an_error_line(run_context, caplog):
    # Pins: a driver failure is logged at ERROR with its reason.
    caplog.set_level(logging.DEBUG, logger="wsp")
    driver = FakeDriver([(None, Outcome(1, False, failure="result:error_during_execution"))])
    run(run_loop(run_context, driver, "TASK"))
    assert any(r.levelno == 40 and "result:error_during_execution" in r.getMessage() for r in caplog.records)


def test_a_crashing_driver_is_logged_with_its_traceback(run_context, caplog):
    # Pins: an exception inside the loop is logged at ERROR with exc_info, then re-raised.
    class Boom(FakeDriver):
        async def query(self, prompt):
            raise RuntimeError("the SDK crashed")

    caplog.set_level(logging.DEBUG, logger="wsp")
    with pytest.raises(RuntimeError):
        run(run_loop(run_context, Boom([(None, text_turn())]), "TASK"))
    crash = [r for r in caplog.records if r.levelno == 40 and "run loop failed" in r.getMessage()]
    assert crash and crash[0].exc_info and "the SDK crashed" in str(crash[0].exc_info[1])


class Clock:
    """A monotonic clock the test moves by hand."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def timed_context(tmp_path, model_dir, monkeypatch):
    from fakes import FakeService
    from wsp.harness.setup import build_run

    clock = Clock()
    monkeypatch.setattr("wsp.harness.context.time.monotonic", clock)
    (tmp_path / "data").mkdir(exist_ok=True)
    context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=None,
        dev_ids=["d1"],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )
    context.clock = clock
    yield context
    context.close()


def test_a_time_limited_run_has_no_call_limit_and_shows_the_time_left(timed_context):
    # Pins: without a budget, calls are counted but never run out, and each tool result ends with the minutes left.
    timed_context.start_clock(30 * 60)
    for number in range(5):
        text = dispatch(
            timed_context, "forward_pass", {"request": {**TF, "texts": [f"t{number}"]}, "explanation": WHY}
        ).text
        assert text.endswith("[session time left: 30 min]") and '"pass": "%d (no call limit)"' % (number + 1) in text
    assert timed_context.closed_reason is None and timed_context.ledger.used == 5


def test_the_time_limit_closes_the_session_and_the_reply_ends_the_run_as_time_limit(timed_context):
    # Pins: once the clock passes the limit every tool is refused, and the agent's reply ends the run with time_limit.
    refused = []

    def late_call():
        timed_context.clock.now += 61
        refused.append(dispatch(timed_context, "python", {"code": "1", "explanation": WHY}).text)

    summary = run(run_loop(timed_context, FakeDriver([(late_call, text_turn())]), "TASK", time_limit=60))
    assert summary["ended"] == "time_limit" and refused[0].startswith("Refused (not run, not counted): the session")
    assert timed_context.state["time_limit_s"] == 60


def test_an_early_final_reply_is_answered_with_keep_going_as_often_as_allowed(timed_context):
    # Pins: with keep_going=2, two early replies get the reminder with the minutes left, the third ends the run.
    driver = FakeDriver([(None, text_turn())])
    summary = run(run_loop(timed_context, driver, "TASK", time_limit=40 * 60, keep_going=2))
    assert driver.prompts == ["TASK", KEEP_GOING.format(minutes=40), KEEP_GOING.format(minutes=40)]
    assert summary["ended"] == "early_finish" and summary["assistant_turns"] == 3
    records = [json.loads(line) for line in open(os.path.join(timed_context.dir, "tool_calls.jsonl"))]
    assert sum(record["kind"] == "notice" and record.get("keep_going") for record in records) == 2


def test_keep_going_stops_once_three_quarters_of_the_time_is_used(timed_context):
    # Pins: a final reply with a quarter of the time or less left ends the run, even with reminders to spare.
    def late_reply():
        timed_context.clock.now += 30 * 60

    driver = FakeDriver([(late_reply, text_turn())])
    summary = run(run_loop(timed_context, driver, "TASK", time_limit=40 * 60, keep_going=2))
    assert driver.prompts == ["TASK"] and summary["ended"] == "early_finish"
