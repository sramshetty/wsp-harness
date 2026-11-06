"""A scripted 'model' (no provider): replays fixed tool calls. It exercises the whole harness (tools, guards, ledger,
logging, audit) with nothing probabilistic. `ScriptedDriver` runs under the real run loop and writes the same events
as a real driver; `run_steps` replays a flat list of calls straight through `dispatch` (for tests of the tools)."""

from __future__ import annotations

import time

from wsp.harness.drivers.base import Driver, Outcome
from wsp.harness.tools import dispatch

from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

ARGUMENT_NAME = {"python": ("python", "code"), "forward": ("forward_pass", "request")}


def run_steps(context: RunContext, steps: list[tuple[str, Any, str]]) -> list[tuple[str, str]]:
    """Replay `steps` through dispatch: [("python", code, explanation) | ("forward", request, explanation)].
    Returns [(kind, result text)]."""
    results = []
    for kind, payload, explanation in steps:
        tool_name, argument = ARGUMENT_NAME[kind]
        results.append((kind, dispatch(context, tool_name, {argument: payload, "explanation": explanation}).text))
    return results


class ScriptedDriver(Driver):
    """Deterministic driver that replays a fixed list of steps (tests and the scripted red team)."""

    def __init__(self, context: RunContext, queries: list[list[tuple[str, Any, str]]]) -> None:
        """Args:
        context: the RunContext.
        queries: one list of steps per query, in the format of `run_steps`; a query past the end of the script makes
            no tool call (the scripted model just ends its message)."""
        self.context, self.queries = context, list(queries)
        self.prompts: list[str] = []
        self._next = 0

    async def open(self) -> None:
        """Nothing to start."""
        self.context.record_event(
            {"t": round(time.time(), 3), "type": "init", "tools": self.context.registry.names(), "model": "scripted"}
        )

    async def close(self) -> None:
        """Nothing to stop."""
        pass

    async def query(self, prompt: str) -> Outcome:
        """Run the next scripted step for `prompt`."""
        self.prompts.append(prompt)
        steps = self.queries[self._next] if self._next < len(self.queries) else []
        self._next += 1
        for kind, payload, explanation in steps:
            tool_name, argument = ARGUMENT_NAME[kind]
            arguments = {argument: payload, "explanation": explanation}
            self.context.record_event(
                {"type": "assistant", "blocks": [{"type": "tool_use", "name": tool_name, "input": arguments}]}
            )
            result = dispatch(self.context, tool_name, arguments)
            self.context.record_event(
                {
                    "type": "user",
                    "blocks": [{"type": "tool_result", "is_error": result.is_error, "text": result.text[:2000]}],
                }
            )
        self.context.record_event({"type": "assistant", "blocks": [{"type": "text", "text": "(scripted)"}]})
        self.context.record_event({"type": "result", "subtype": "success"})
        return Outcome(turns=len(steps) + 1, used_tool=bool(steps))
