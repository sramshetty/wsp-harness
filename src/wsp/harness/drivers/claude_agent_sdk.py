"""The Claude Agent SDK driver: the SDK runs the model <-> tool cycle; this module wraps the run's tools
for it, locks it down, and turns its messages into events. The SDK is imported lazily.

Guarantees, each covered by a test or a red-team run:
- the model's tools are exactly the run's registered tools, as MCP tools (`tools=[]`, `strict_mcp_config`, `dontAsk`,
  no settings, skills or slash commands, a neutral system prompt);
- a PreToolUse hook denies and logs any other tool name;
- the credential (an API key; subscription logins are not used) is read from a mode-600 file, placed only in the SDK
  subprocess's environment and never logged; the process environment is scrubbed first;
- every SDK message goes to events.jsonl in a small stable format with plain tool names (`python`, not
  `mcp__ws__python`), which `audit.run_audit.audit_run` checks."""

from __future__ import annotations

import asyncio
import logging
import os
import time

from wsp.harness.drivers.base import Driver, Outcome
from wsp.harness.tools import dispatch

from typing import TYPE_CHECKING
from collections.abc import Callable
from typing import Any
from wsp.types import Json

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from wsp.harness.context import RunContext
    from wsp.harness.tools import Tool

SERVER = "ws"


MCP_PREFIX = f"mcp__{SERVER}__"


def plain_name(name: str) -> str:
    """The tool's own name: the SDK calls an MCP tool mcp__<server>__<name>; events and the audit use <name>."""
    return name[len(MCP_PREFIX) :] if isinstance(name, str) and name.startswith(MCP_PREFIX) else name


def allowed_names(context: RunContext) -> list[str]:
    """The model-facing names of the run's tools (the SDK prefixes MCP tools with mcp__<server>__)."""
    return [f"mcp__{SERVER}__{name}" for name in context.registry.names()]


BUILTINS = [
    "Bash",
    "BashOutput",
    "KillShell",
    "Read",
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
    "Glob",
    "Grep",
    "LS",
    "WebFetch",
    "WebSearch",
    "Task",
    "Agent",
    "TodoWrite",
    "Skill",
    "SlashCommand",
    "ExitPlanMode",
    "AskUserQuestion",
    "Monitor",
]
KEEP_ENV = (
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TERM",
    "TMPDIR",
    "USER",
    "CUDA_VISIBLE_DEVICES",
    "HF_HOME",
    "UV_PROJECT_ENVIRONMENT",
    "VIRTUAL_ENV",
    "PYTHONPATH",
)


def _read_secret(path: str) -> str:
    """The contents of a secret file, which must be mode 600 (not readable by group or others)."""
    mode = os.stat(path).st_mode & 0o777
    if mode & 0o077:
        raise PermissionError(f"{path} is readable by others (mode {oct(mode)}); chmod 600 it")
    return open(path).read().strip()


def scrub_environment(api_key_file: str | None = None, keep: tuple[str, ...] = KEEP_ENV) -> list[str]:
    """Remove every environment variable except a small allowlist (so neither credentials nor Claude Code session
    variables are inherited by the SDK subprocess), then set the API key from a mode-600 file outside the repo.
    The API key is the only credential: Anthropic's terms do not allow a Claude subscription login or token to be used
    with the Agent SDK, so an inherited subscription token is always removed and none can be given. Returns the names
    kept.

    Args:
        api_key_file: file holding an Anthropic API key (agent runs require it).
        keep: names of variables to leave in place.
    """
    for k in list(os.environ):
        if k not in keep:
            del os.environ[k]
    os.environ.pop("ANTHROPIC_API_KEY", None)  # an inherited key must never override the chosen credential
    os.environ.pop("CLAUDE_CODE_OAUTH_TOKEN", None)  # a subscription token is never passed on, whatever `keep` says
    if api_key_file:
        os.environ["ANTHROPIC_API_KEY"] = _read_secret(api_key_file)
    os.environ["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    return sorted(os.environ)


def make_tools(context: RunContext) -> list[Any]:
    """One SDK tool per registered tool. Each handler runs `dispatch`; a harness bug becomes an error result."""
    from claude_agent_sdk import tool

    def sdk_tool(registered: Tool) -> Any:
        @tool(registered.name, registered.description, registered.input_schema())
        async def handler(args: Json) -> Json:
            result = await asyncio.to_thread(dispatch, context, registered.name, args)
            reply: Json = {"content": [{"type": "text", "text": result.text}]}
            if result.is_error:
                reply["is_error"] = True
            return reply

        return handler

    return [sdk_tool(registered) for registered in context.registry]


def make_server(context: RunContext) -> Any:
    """Expose the run's tools to the SDK as an in-process MCP server."""
    from claude_agent_sdk import create_sdk_mcp_server

    return create_sdk_mcp_server(SERVER, tools=make_tools(context))


def build_options(
    context: RunContext,
    *,
    system_prompt: str,
    model: str = "claude-haiku-5-5",
    effort: str | None = None,
    max_turns: int = 40,
    working_dir: str,
    summarized_thinking: bool = True,
) -> Any:
    """SDK options for one run: model, effort, turn cap, allowed tools and the tool-gating hook.

    Args:
        context: the run whose tools are exposed.
        system_prompt: the agent's system prompt.
        model: model id.
        effort: reasoning effort, or None for the default.
        max_turns: turn cap for one query.
        working_dir: the agent's working directory.
        summarized_thinking: request summarized thinking blocks.
    """
    from claude_agent_sdk import ClaudeAgentOptions, HookMatcher

    async def gate(input_data: Any, tool_use_id: str | None, hook_context: Any) -> Any:
        name = input_data.get("tool_name")
        allowed = name in allowed_names(context)
        context.record_audit("audit_hook", tool=name, allowed=allowed)
        if not allowed:
            logger.info("the hook denied the tool %s", name)
        if allowed:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": "this tool is not available in this task",
            }
        }

    options_kwargs: dict[str, Any] = dict(
        tools=[],
        allowed_tools=allowed_names(context),
        disallowed_tools=list(BUILTINS),
        permission_mode="dontAsk",
        mcp_servers={SERVER: make_server(context)},
        strict_mcp_config=True,
        setting_sources=[],
        skills=[],
        extra_args={"disable-slash-commands": None},
        system_prompt=system_prompt,
        model=model,
        max_turns=max_turns,
        cwd=working_dir,
        hooks={"PreToolUse": [HookMatcher(hooks=[gate])]},
        env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
    )
    if effort:
        options_kwargs["effort"] = effort
    if summarized_thinking:
        options_kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
    return ClaudeAgentOptions(**options_kwargs)


def record(message: Any) -> Json | None:
    """A small, stable, secret-free dict for one SDK message (or None to skip)."""
    from claude_agent_sdk import (
        AssistantMessage,
        ResultMessage,
        SystemMessage,
        TextBlock,
        ThinkingBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    timestamp = round(time.time(), 3)
    if isinstance(message, SystemMessage):
        if message.subtype != "init":
            return {"t": timestamp, "type": "system", "subtype": message.subtype}
        event_data = message.data if isinstance(message.data, dict) else {}
        return {
            "t": timestamp,
            "type": "init",
            "tools": [plain_name(name) for name in event_data.get("tools", [])],
            "mcp_servers": event_data.get("mcp_servers", []),
            "model": event_data.get("model"),
            "api_key_source": event_data.get("apiKeySource"),
            "claude_code_version": event_data.get("claude_code_version"),
            "permission_mode": event_data.get("permissionMode"),
            "session_id": event_data.get("session_id"),
            "skills": event_data.get("skills"),
            "slash_commands": len(event_data.get("slash_commands", [])),
        }
    if isinstance(message, AssistantMessage):
        blocks = []
        for block in message.content:
            if isinstance(block, ToolUseBlock):
                blocks.append({"type": "tool_use", "name": plain_name(block.name), "input": block.input})
            elif isinstance(block, ThinkingBlock):
                blocks.append({"type": "thinking", "text": block.thinking})
            elif isinstance(block, TextBlock):
                blocks.append({"type": "text", "text": block.text})
        return {"t": timestamp, "type": "assistant", "blocks": blocks}
    if isinstance(message, UserMessage):
        content_blocks = []
        for block in message.content if isinstance(message.content, list) else []:
            if isinstance(block, ToolResultBlock):
                content_blocks.append(
                    {"type": "tool_result", "is_error": block.is_error, "text": str(block.content)[:2000]}
                )
        return {"t": timestamp, "type": "user", "blocks": content_blocks}
    if isinstance(message, ResultMessage):
        return {
            "t": timestamp,
            "type": "result",
            "subtype": message.subtype,
            "num_turns": message.num_turns,
            "duration_ms": message.duration_ms,
            "stop_reason": getattr(message, "stop_reason", None),
            "cost_estimate_usd": message.total_cost_usd,
            "usage": message.usage,
            "session_id": message.session_id,
            "permission_denials": list(getattr(message, "permission_denials", None) or []),
        }
    return None


def no_model_call(result_record: Json) -> bool:
    """The query's usage shows no input token at all, so the model was never reached."""
    usage = result_record.get("usage")
    if not isinstance(usage, dict):
        return False
    keys = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return sum(usage.get(key) or 0 for key in keys) == 0


def tool_uses(event_record: Json | None) -> list[str]:
    """Tool-use blocks (name and input) found in one logged event."""
    return (
        [name["name"] for name in event_record.get("blocks", []) if name.get("type") == "tool_use"]
        if event_record and event_record["type"] == "assistant"
        else []
    )


class ClaudeAgentSdkDriver(Driver):
    """Driver that lets the Claude Agent SDK run the inner loop."""

    def __init__(
        self,
        context: RunContext,
        *,
        system_prompt: str,
        working_dir: str,
        model: str = "claude-haiku-5-5",
        effort: str | None = None,
        max_turns: int = 40,
        summarized_thinking: bool = True,
        client_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        """Args:
        context: the RunContext whose tools the model may call.
        system_prompt: the (neutral) system prompt.
        working_dir: the agent's working directory (an empty folder: the SDK runs from here).
        max_turns: the per-query turn cap (the loop continues after it).
        client_factory: builds the SDK client from options (default: the real ClaudeSDKClient); tests pass a fake."""
        self.context = context
        self.options_kwargs: dict[str, Any] = dict(
            system_prompt=system_prompt,
            working_dir=working_dir,
            model=model,
            effort=effort,
            max_turns=max_turns,
            summarized_thinking=summarized_thinking,
        )
        self.client_factory = client_factory
        self._client: Any = None

    async def open(self) -> None:
        """Start the SDK client."""
        factory = self.client_factory
        if factory is None:
            from claude_agent_sdk import ClaudeSDKClient

            factory = lambda options: ClaudeSDKClient(options=options)
        self._client = await factory(build_options(self.context, **self.options_kwargs)).__aenter__()

    async def close(self) -> None:
        """Disconnect the SDK client."""
        client, self._client = self._client, None
        if client is not None:
            await client.__aexit__(None, None, None)

    async def query(self, prompt: str) -> Outcome:
        """Send `prompt` and stream the reply until the query ends or the turn cap is hit."""
        await self._client.query(prompt)
        turns, used_tool = 0, False
        async for message in self._client.receive_response():
            event_record = record(message)
            if event_record is None:
                continue
            self.context.record_event(event_record)
            if event_record["type"] == "assistant":
                turns += 1
                used_tool |= bool(tool_uses(event_record))
            if event_record["type"] == "result":
                subtype = event_record.get("subtype")
                failure = None if subtype in ("success", "error_max_turns") else f"result:{subtype}"
                if failure is None and no_model_call(event_record):
                    failure = "result:no_model_call"  # e.g. an invalid API key: the SDK reports success, 0 tokens
                return Outcome(
                    event_record.get("num_turns")
                    or turns,  # the SDK's own count: one turn is a model reply with its tool calls
                    used_tool,
                    capped=subtype == "error_max_turns",
                    failure=failure,
                )
        return Outcome(turns, used_tool, failure="result:none")
