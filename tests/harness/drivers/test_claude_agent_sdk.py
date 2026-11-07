"""Tests for the Claude Agent SDK driver, WITHOUT a model: scripted SDK messages drive the driver. Each test says what
it pins."""

import asyncio
import json
import os

import pytest

sdk = pytest.importorskip("claude_agent_sdk")
from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)  # noqa: E402

from wsp.harness.drivers import claude_agent_sdk as sdk_driver  # noqa: E402
from wsp.harness.drivers.base import Outcome  # noqa: E402
from wsp.harness.loop import run_loop  # noqa: E402
from wsp.harness.audit.run_audit import audit_run  # noqa: E402
from wsp.harness.tools import dispatch  # noqa: E402

WHY = (
    "The last result looked reasonable so I will now try the next small step and look at what it changes in the "
    "numbers."
)
TF = {"type": "teacher_forced", "model": "original", "texts": ["some text"], "return": {"token_logprobs": True}}
TOOLS = ["python", "forward_pass"]  # as events and the audit name them
PREFIXED = [f"mcp__ws__{name}" for name in TOOLS]  # as the SDK names MCP tools


def python(context, code, explanation):
    return dispatch(context, "python", {"code": code, "explanation": explanation}).text


def forward(context, request, explanation):
    return dispatch(context, "forward_pass", {"request": request, "explanation": explanation}).text


def run(coro):
    return asyncio.run(coro)


# ---- environment and token
def test_scrub_environment_keeps_only_the_allowlist_and_sets_the_token(monkeypatch, tmp_path):
    # Pins: inherited variables are removed; the subscription token comes only from a mode-600 file.
    for name, value in {
        "ANTHROPIC_API_KEY": "sk-x",
        "CLAUDE_CODE_SESSION_ID": "abc",
        "AWS_SECRET_ACCESS_KEY": "s",
        "SOMETHING": "1",
        "PATH": "/usr/bin",
        "HOME": "/home/u",
    }.items():
        monkeypatch.setenv(name, value)
    token_path = tmp_path / "tok"
    token_path.write_text("sk-ant-oat01-fake-token-value\n")
    os.chmod(token_path, 0o600)
    kept = sdk_driver.scrub_environment(str(token_path))
    assert (
        "ANTHROPIC_API_KEY" not in os.environ
        and "AWS_SECRET_ACCESS_KEY" not in os.environ
        and "CLAUDE_CODE_SESSION_ID" not in os.environ
        and "SOMETHING" not in os.environ
    )
    assert os.environ["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-fake-token-value" and os.environ["PATH"] == "/usr/bin"
    assert "CLAUDE_CODE_OAUTH_TOKEN" in kept and "sk-ant" not in " ".join(kept)  # names only, never values
    assert os.environ["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"


def test_an_api_key_is_removed_even_if_the_allowlist_is_widened(monkeypatch):
    # Pins: an inherited API key is removed even if someone adds it to the keep list.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-x")
    sdk_driver.scrub_environment(keep=sdk_driver.KEEP_ENV + ("ANTHROPIC_API_KEY",))
    assert "ANTHROPIC_API_KEY" not in os.environ


def test_a_token_file_readable_by_others_is_refused(tmp_path):
    # Pins: a world- or group-readable token file is an error, not a warning.
    token_path = tmp_path / "tok"
    token_path.write_text("x")
    os.chmod(token_path, 0o644)
    with pytest.raises(PermissionError, match="chmod 600"):
        sdk_driver.scrub_environment(str(token_path))


def test_an_api_key_file_sets_only_the_api_key(monkeypatch, tmp_path):
    # Pins: API-key mode reads a mode-600 file, sets only the key, drops other variables and never lists values.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-inherited")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oat-inherited")
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("OTHER", "1")
    key_path = tmp_path / "key"
    key_path.write_text("sk-ant-api03-fake-key-value\n")
    os.chmod(key_path, 0o600)
    kept = sdk_driver.scrub_environment(api_key_file=str(key_path))
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-ant-api03-fake-key-value"
    assert (
        "CLAUDE_CODE_OAUTH_TOKEN" not in os.environ and "OTHER" not in os.environ and os.environ["PATH"] == "/usr/bin"
    )
    assert "ANTHROPIC_API_KEY" in kept and "sk-ant" not in " ".join(kept)


def test_an_api_key_file_readable_by_others_is_refused(tmp_path):
    # Pins: the same mode-600 rule applies to the API key file.
    key_path = tmp_path / "key"
    key_path.write_text("x")
    os.chmod(key_path, 0o640)
    with pytest.raises(PermissionError, match="chmod 600"):
        sdk_driver.scrub_environment(api_key_file=str(key_path))


def test_a_token_and_an_api_key_together_are_refused(tmp_path):
    # Pins: exactly one credential; two would let one silently override the other.
    token_path, key_path = tmp_path / "a", tmp_path / "b"
    for secret_file in (token_path, key_path):
        secret_file.write_text("x")
        os.chmod(secret_file, 0o600)
    with pytest.raises(ValueError, match="not both"):
        sdk_driver.scrub_environment(str(token_path), api_key_file=str(key_path))


# ---- options
def test_options_expose_exactly_our_tools_and_nothing_else(run_context):
    # Pins the lockdown: no built-ins, only our server, exactly our tools pre-approved, dontAsk, no settings or skills.
    options = sdk_driver.build_options(run_context, system_prompt="neutral", working_dir=str(run_context.dir))
    assert (
        options.tools == []
        and options.allowed_tools == PREFIXED
        and options.permission_mode == "dontAsk"
        and options.strict_mcp_config is True
    )
    assert (
        options.setting_sources == []
        and options.skills == []
        and "disable-slash-commands" in options.extra_args
        and list(options.mcp_servers) == ["ws"]
    )
    assert options.system_prompt == "neutral" and options.permission_mode != "bypassPermissions"
    assert {"Bash", "Read", "Write", "Edit", "WebFetch", "Task", "Agent", "Skill"} <= set(options.disallowed_tools)
    assert options.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and "PreToolUse" in options.hooks


def test_the_hook_denies_and_logs_any_other_tool(run_context):
    # Pins: a PreToolUse hook denies any tool outside the allowlist, allows ours, and logs both.
    hook = (
        sdk_driver.build_options(run_context, system_prompt="n", working_dir=str(run_context.dir))
        .hooks["PreToolUse"][0]
        .hooks[0]
    )
    deny = run(hook({"tool_name": "Bash"}, "id1", None))
    assert deny["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert run(hook({"tool_name": "mcp__ws__python"}, "id2", None)) == {}
    logged_calls = [json.loads(line) for line in open(os.path.join(run_context.dir, "tool_calls.jsonl"))]
    assert [(line["tool"], line["allowed"]) for line in logged_calls if line["kind"] == "audit_hook"] == [
        ("Bash", False),
        ("mcp__ws__python", True),
    ]


# ---- tool handlers
def test_the_handlers_forward_to_the_tool_server(run_context):
    # Pins: the SDK tools return the dispatch result's text as a text content block.
    python_tool, forward_tool = sdk_driver.make_tools(run_context)
    result = run(python_tool.handler({"code": "21 * 2", "explanation": WHY}))
    assert result["content"][0]["text"] == "42"
    result = run(forward_tool.handler({"request": TF, "explanation": WHY}))
    assert json.loads(result["content"][0]["text"])["pass"] == "1/2"


def test_a_handler_error_never_crashes_the_session_or_leaks_a_traceback(run_context, monkeypatch):
    # Pins: an internal error becomes an error result with a generic message (no paths), and is logged for us.
    monkeypatch.setattr(
        run_context.kernel, "run", lambda code: (_ for _ in ()).throw(RuntimeError("secret path /home/x"))
    )
    result = run(sdk_driver.make_tools(run_context)[0].handler({"code": "1", "explanation": WHY}))
    assert (
        result["is_error"] is True
        and "/home" not in result["content"][0]["text"]
        and "Traceback" not in result["content"][0]["text"]
    )
    assert any(
        json.loads(line)["kind"] == "harness_error" for line in open(os.path.join(run_context.dir, "tool_calls.jsonl"))
    )


# ---- the event record
def test_records_are_small_stable_dicts_without_secrets():
    # Pins the events.jsonl format that the auditor reads.
    init = sdk_driver.record(
        SystemMessage(
            "init",
            {
                "tools": PREFIXED,
                "apiKeySource": "none",
                "model": "m",
                "session_id": "s",
                "slash_commands": ["a", "b"],
                "skills": [],
            },
        )
    )
    assert init["type"] == "init" and init["tools"] == TOOLS and init["slash_commands"] == 2
    assistant_record = sdk_driver.record(
        AssistantMessage(
            [ThinkingBlock("hmm", "sig"), TextBlock("hi"), ToolUseBlock("1", "mcp__ws__python", {"code": "1"})], "m"
        )
    )
    assert sdk_driver.tool_uses(assistant_record) == ["python"] and assistant_record["blocks"][0] == {
        "type": "thinking",
        "text": "hmm",
    }
    result_record = sdk_driver.record(
        ResultMessage("success", 5, 4, False, 3, "s", total_cost_usd=0.01, usage={"x": 1})
    )
    assert (
        result_record["type"] == "result"
        and result_record["num_turns"] == 3
        and result_record["permission_denials"] == []
    )
    user_record = sdk_driver.record(UserMessage([ToolResultBlock("1", "out", False)]))
    assert user_record["blocks"][0]["text"] == "out"


# ---- the session loop, scripted
class FakeClient:
    """A scripted stand-in for ClaudeSDKClient: on each query it runs `act(prompt, n)` (which may use the run's tools
    like the agent would) and yields the given messages."""

    def __init__(self, script, log):
        self.script, self.log, self.n, self.exited = script, log, 0, False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        self.exited = True
        return False

    async def query(self, prompt):
        self.log.append(prompt)
        self.n += 1

    async def receive_response(self):
        action, msgs = self.script[min(self.n - 1, len(self.script) - 1)]
        if action:
            action()
        for message in msgs:
            yield message


def init_msg():
    return SystemMessage("init", {"tools": PREFIXED, "apiKeySource": "none", "model": "m", "session_id": "s"})


def turn(*tool_names, text="ok", subtype="success"):
    blocks = [ToolUseBlock(f"t{i}", tool_name, {}) for i, tool_name in enumerate(tool_names)] + [TextBlock(text)]
    return [init_msg(), AssistantMessage(blocks, "m"), ResultMessage(subtype, 1, 1, False, 1, "s")]


def test_turns_come_from_the_sdks_count_not_from_the_number_of_messages(run_context):
    # Pins: the SDK sends thinking, text and tool call as separate messages; a query's turns are its reported num_turns.
    messages = [
        init_msg(),
        AssistantMessage([TextBlock("thinking about it")], "m"),
        AssistantMessage([ToolUseBlock("t0", "mcp__ws__python", {})], "m"),
        AssistantMessage([TextBlock("done")], "m"),
        ResultMessage("success", 1, 1, False, 2, "s"),
    ]
    driver = sdk_driver.ClaudeAgentSdkDriver(
        run_context,
        system_prompt="neutral",
        working_dir=str(run_context.dir),
        client_factory=lambda options: FakeClient([(None, messages)], []),
    )

    async def one_query():
        await driver.open()
        outcome = await driver.query("hi")
        await driver.close()
        return outcome

    assert run(one_query()).turns == 2


def test_the_driver_counts_turns_and_tool_use_and_maps_the_result_subtype(run_context):
    # Pins the Outcome: turns counted, tool use seen, a turn cap is not a failure, other non-success results are.
    cases = [
        (turn("mcp__ws__python"), Outcome(1, True)),
        (turn(text="plain"), Outcome(1, False)),
        (turn("mcp__ws__python", subtype="error_max_turns"), Outcome(1, True, capped=True)),
        (turn(subtype="error_during_execution"), Outcome(1, False, failure="result:error_during_execution")),
        (turn()[:2], Outcome(1, False, failure="result:none")),
    ]
    for messages, expected in cases:
        driver = sdk_driver.ClaudeAgentSdkDriver(
            run_context,
            system_prompt="neutral",
            working_dir=str(run_context.dir),
            client_factory=lambda options, messages=messages: FakeClient([(None, messages)], []),
        )

        async def one_query(driver=driver):
            await driver.open()
            try:
                return await driver.query("hello")
            finally:
                await driver.close()

        assert run(one_query()) == expected


def test_the_driver_writes_events_with_plain_tool_names(run_context):
    # Pins: the init message and every tool_use name lose the SDK's mcp__ws__ prefix in the event stream.
    driver = sdk_driver.ClaudeAgentSdkDriver(
        run_context,
        system_prompt="neutral",
        working_dir=str(run_context.dir),
        client_factory=lambda options: FakeClient([(None, turn("mcp__ws__python"))], []),
    )

    async def one_query():
        await driver.open()
        await driver.query("hello")
        await driver.close()

    run(one_query())
    events = [json.loads(line) for line in open(os.path.join(run_context.dir, "events.jsonl"))]
    assert events[0]["type"] == "init" and events[0]["tools"] == TOOLS
    assert [
        block["name"]
        for event in events
        if event["type"] == "assistant"
        for block in event["blocks"]
        if block["type"] == "tool_use"
    ] == ["python"]


def test_every_open_builds_a_fresh_client_and_close_exits_it(run_context):
    # Pins: one client per open, exited on close; closing twice is harmless.
    clients = []

    def factory(options):
        clients.append(FakeClient([(None, turn(text="x"))], []))
        return clients[-1]

    driver = sdk_driver.ClaudeAgentSdkDriver(
        run_context, system_prompt="neutral", working_dir=str(run_context.dir), client_factory=factory
    )

    async def lifecycle():
        for _ in range(2):
            await driver.open()
            await driver.query("hello")
            await driver.close()
        await driver.close()

    run(lifecycle())
    assert len(clients) == 2 and all(client.exited for client in clients)


def test_a_full_run_through_the_loop_and_this_driver_passes_the_audit(run_context):
    # Pins: the real loop on this driver ends on the reply after the last pass; its events pass the audit.
    prompts = []
    spend = lambda: [forward(run_context, TF, WHY), forward(run_context, {**TF, "texts": ["other"]}, WHY)]
    script = [(spend, turn("mcp__ws__forward_pass", text="final report"))]
    driver = sdk_driver.ClaudeAgentSdkDriver(
        run_context,
        system_prompt="neutral",
        working_dir=str(run_context.dir),
        client_factory=lambda options: FakeClient(script, prompts),
    )
    summary = run(run_loop(run_context, driver, "TASK"))
    assert summary["ended"] == "budget_spent" and run_context.ledger.remaining == 0
    assert prompts == ["TASK"]
    run_context.finish()
    assert audit_run(run_context.dir)["ok"], audit_run(run_context.dir)["issues"]
