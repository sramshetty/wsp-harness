"""The tool contract: the abstract base, the registry, and `dispatch` applied to a dummy tool (no kernel use, no model).
Each test says what it pins."""

import json
import logging
import os
import threading
import time

import pytest
from fakes import FakeService

from wsp.harness.setup import build_run
from wsp.harness.tools import ForwardPassTool, PythonTool, Tool, ToolRegistry, default_tools, dispatch
from wsp.harness.tools.base import EXPLANATION_DESCRIPTION, OUT_CAP

WHY = "I am checking what this dummy tool does, so I will call it once and read the answer carefully."


class Echo(Tool):
    name = "echo"
    description = "Return the text."
    properties = {"text": {"type": "string"}}
    required = ("text",)

    def run(self, context, text=""):
        return text


class Slow(Tool):
    name = "slow"
    description = "Sleep, then return."
    properties = {}

    def run(self, context):
        time.sleep(0.8)
        return "done"


class Broken(Tool):
    name = "broken"
    description = "Always fails."
    properties = {}

    def run(self, context):
        raise RuntimeError("secret path /home/x")


class Free(Tool):
    name = "free"
    description = "Needs no explanation."
    properties = {}
    needs_explanation = False

    def run(self, context):
        return "free"


@pytest.fixture
def context(tmp_path, model_dir):
    (tmp_path / "data").mkdir()
    run_context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=2,
        dev_ids=["d1"],
        tools=[Echo(), Slow(), Broken(), Free()],
        allow_unsafe_launcher=True,
    )
    yield run_context
    run_context.close()


def call(context, name, arguments):
    return dispatch(context, name, arguments)


# ---- the base class and the registry
def test_the_base_class_cannot_be_instantiated_and_a_tool_must_implement_run():
    # Pins: Tool is abstract; a subclass without `run` cannot be created.
    with pytest.raises(TypeError):
        Tool()

    class NoRun(Tool):
        name, description, properties = "norun", "x", {}

    with pytest.raises(TypeError):
        NoRun()


def test_the_schema_always_requires_an_explanation_unless_the_tool_opts_out():
    # Pins: the base class adds a required `explanation` to every schema; `needs_explanation = False` leaves it alone.
    schema = Echo().input_schema()
    assert schema["type"] == "object" and set(schema["properties"]) == {"text", "explanation"}
    assert schema["required"] == ["text", "explanation"]
    assert schema["properties"]["explanation"]["description"] == EXPLANATION_DESCRIPTION
    assert "explanation" not in Free().input_schema()["properties"] and Free().input_schema()["required"] == []
    assert Echo().spec() == {"name": "echo", "description": "Return the text.", "input_schema": schema}
    assert "explanation" not in Echo.properties  # the shared class attribute is not mutated


def test_the_registry_rejects_duplicates_and_tools_that_break_the_contract():
    # Pins: duplicates, non-tools, bad names, a missing description and undeclared required arguments are errors.
    registry = ToolRegistry([Echo()])
    with pytest.raises(ValueError, match="already registered"):
        registry.register(Echo())
    with pytest.raises(TypeError):
        registry.register(object())

    class BadName(Echo):
        name = "Bad-Name"

    class NoDescription(Echo):
        name, description = "nodesc", ""

    class Undeclared(Echo):
        name, required = "undeclared", ("missing",)

    for bad in (BadName(), NoDescription(), Undeclared()):
        with pytest.raises(ValueError):
            registry.register(bad)


def test_the_registry_lists_names_specs_and_tools_in_registration_order():
    # Pins: names() and iteration keep the registration order; get() is None for unknown or non-string names.
    registry = ToolRegistry([Echo(), Slow()])
    assert registry.names() == ["echo", "slow"] and [tool.name for tool in registry] == ["echo", "slow"]
    assert [spec["name"] for spec in registry.specs()] == ["echo", "slow"] and len(registry) == 2
    assert registry.get("nope") is None and registry.get(5) is None and registry.get("echo").name == "echo"


def test_the_default_tools_are_the_two_basic_tools_and_the_policy_reaches_the_forward_pass_tool():
    # Pins: the basic condition is python + forward_pass, in that order; the feedback policy is the forward tool's.
    tools = default_tools("a policy object")
    assert [type(tool) for tool in tools] == [PythonTool, ForwardPassTool] and tools[1].policy == "a policy object"
    assert ToolRegistry(default_tools()).names() == ["python", "forward_pass"]


def test_a_run_offers_exactly_the_registered_tools_and_records_their_names(context):
    # Pins: the experiment condition is the registry; the tool names are recorded in state.json for the audit.
    assert context.registry.names() == ["echo", "slow", "broken", "free"]
    context.save_state()
    assert json.load(open(os.path.join(context.dir, "state.json")))["tools"] == ["echo", "slow", "broken", "free"]


# ---- dispatch applied to dummy tools
def test_dispatch_runs_a_tool_with_only_its_declared_arguments(context):
    # Pins: the declared arguments reach `run`; the explanation and unknown extras do not (extras are ignored).
    result = call(context, "echo", {"text": "hello", "explanation": WHY, "extra": 1})
    assert result.text == "hello" and not result.is_error


def test_dispatch_refuses_an_unknown_tool_and_non_dict_arguments_are_empty(context):
    # Pins: an unknown tool name is refused free and counted; arguments that are not a dict count as none.
    result = call(context, "nope", {})
    assert result.text.startswith("Refused (not run, not counted): there is no tool named 'nope'")
    assert context.state["refused"]["unknown_tool"] == 1 and context.state["calls"] == 0
    assert call(context, "echo", "not a dict").text.startswith("Refused (not run, not counted): explain")


def test_a_closed_session_refuses_every_tool_free(context):
    # Pins: once the turn cap closes the session, every call (known, unknown, explanation-free) is refused and not run.
    context.state["turn_cap_reached"] = True
    for name in ("echo", "free", "nope"):
        result = call(context, name, {"text": "hi", "explanation": WHY})
        assert result.text.startswith("Refused (not run, not counted): the session is closed")
    assert context.state["refused"]["closed"] == 3 and context.state["calls"] == 0


def test_dispatch_requires_a_real_explanation_and_tracks_the_streak(context):
    # Pins: short, missing or non-string explanations are refused free; the streak resets on an accepted call.
    for explanation in ("", "ok", None, 5):
        assert call(context, "echo", {"text": "x", "explanation": explanation}).text.startswith("Refused (not run")
    assert context.state["unexplained_streak"] == 4 and context.state["calls"] == 4
    assert call(context, "echo", {"text": "x", "explanation": WHY}).text == "x"
    assert context.state["unexplained_streak"] == 0
    assert call(context, "free", {}).text == "free"


def test_dispatch_records_each_accepted_explanation_in_order(context):
    # Pins: explanations.md has one entry per ACCEPTED call, tagged with the tool name and the call number.
    call(context, "echo", {"text": "a", "explanation": "FIRST " + WHY})
    call(context, "echo", {"text": "b", "explanation": "short"})
    call(context, "echo", {"text": "c", "explanation": "THIRD " + WHY})
    text = open(os.path.join(context.dir, "explanations.md")).read()
    assert text.index("FIRST") < text.index("THIRD") and "short" not in text and "(echo)" in text
    assert "## call 3 (echo)" in text


def test_dispatch_serialises_calls_and_refuses_a_concurrent_one_free(context):
    # Pins: a second call that arrives while one runs is refused (busy) and the first still completes.
    results = {}
    thread = threading.Thread(target=lambda: results.setdefault("slow", call(context, "slow", {"explanation": WHY})))
    thread.start()
    time.sleep(0.3)
    busy = call(context, "echo", {"text": "x", "explanation": WHY})
    thread.join()
    assert busy.text.startswith("Refused (not run, not counted): another tool call") and not busy.is_error
    assert results["slow"].text == "done" and context.state["refused"]["busy"] == 1
    assert call(context, "echo", {"text": "again", "explanation": WHY}).text == "again"  # the lock was released


def test_dispatch_cuts_long_output_once(context):
    # Pins: the agent never receives more than OUT_CAP characters back, with a marker; short output is untouched.
    result = call(context, "echo", {"text": "x" * (OUT_CAP + 500), "explanation": WHY})
    assert len(result.text) < OUT_CAP + 100 and f"output cut at {OUT_CAP} characters" in result.text
    assert result.text.count("output cut") == 1
    assert call(context, "echo", {"text": "short", "explanation": WHY}).text == "short"


def test_dispatch_turns_a_tool_crash_into_a_generic_error_and_logs_it(context):
    # Pins: a tool exception becomes a generic error with no traceback or path, is logged, and releases the lock.
    result = call(context, "broken", {"explanation": WHY})
    assert result.is_error and "/home" not in result.text and "Traceback" not in result.text
    records = [json.loads(line) for line in open(os.path.join(context.dir, "tool_calls.jsonl"))]
    assert any(record["kind"] == "harness_error" and record["tool"] == "broken" for record in records)
    assert call(context, "echo", {"text": "ok", "explanation": WHY}).text == "ok"


def test_dispatch_logs_calls_refusals_and_crashes_at_the_right_levels(context, caplog):
    # Pins: accepted call = INFO (arguments at DEBUG); a refusal = INFO; a tool crash = ERROR with its traceback.
    caplog.set_level(logging.DEBUG, logger="wsp")
    call(context, "echo", {"text": "hello", "explanation": WHY})
    call(context, "nope", {})
    call(context, "broken", {"explanation": WHY})
    messages = {level: [r.getMessage() for r in caplog.records if r.levelno == level] for level in (10, 20, 40)}
    assert any("echo done in" in m for m in messages[20]) and any("refused nope" in m for m in messages[20])
    assert any("echo arguments" in m and "hello" in m for m in messages[10])
    crash = [r for r in caplog.records if r.levelno == 40]
    assert len(crash) == 1 and "broken crashed" in crash[0].getMessage() and crash[0].exc_info
