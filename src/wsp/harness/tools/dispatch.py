"""The one place that applies the run's policy to a tool call: unknown tool, one call at a time, the explanation rule,
refusal logging and the output cut. Tools hold only their own logic."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass

from wsp.harness.logs import shorten
from wsp.harness.tools.base import cut_output

from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

logger = logging.getLogger(__name__)

BUSY = "Refused (not run, not counted): another tool call is still running. Make one call at a time."
CLOSED = (
    "Refused (not run, not counted): the session is closed and every tool is refused. Reply now, without a tool call, "
    "with your final choice and report."
)
INTERNAL_ERROR = "Internal harness error; the call was not completed. Try again or continue."


@dataclass
class ToolResult:
    """Text returned to the agent, and whether it is an error."""

    text: str  # what the agent sees
    is_error: bool = False  # a harness bug, not a refusal: drivers pass this on to the SDK


def dispatch(context: RunContext, name: str, arguments: Any) -> ToolResult:
    """Run one tool call for the agent.

    Args:
        context: the RunContext (registry, lock, state, logging).
        name: the tool name the model asked for.
        arguments: the arguments the model gave (anything that is not a dict counts as no arguments).

    Returns:
        ToolResult. Refusals are results with is_error False; only an internal failure sets it.
    """
    if context.closed_reason:
        context.refuse("closed", str(name), why=context.closed_reason)
        return ToolResult(CLOSED)
    tool = context.registry.get(name)
    if tool is None:
        context.refuse("unknown_tool", str(name))
        return ToolResult(f"Refused (not run, not counted): there is no tool named {name!r}.")
    arguments = arguments if isinstance(arguments, dict) else {}
    if not context.lock.acquire(blocking=False):
        context.refuse("busy", name)
        return ToolResult(BUSY)
    try:
        context.state["calls"] += 1
        if tool.needs_explanation:
            explanation = arguments.get("explanation")
            if not context.explained(explanation):
                context.state["unexplained_streak"] += 1
                context.refuse("no_explanation", name, streak=context.state["unexplained_streak"])
                return ToolResult(
                    f"Refused (not run, not counted): explain in plain English, in at least {context.min_words} words "
                    "(3 to 8 sentences), what the last result showed, what you conclude, "
                    "what you will do now and why, before the call."
                )
            context.state["unexplained_streak"] = 0
            with open(os.path.join(context.dir, "explanations.md"), "a") as file:
                file.write(f"## call {context.state['calls']} ({name})\n{explanation.strip()}\n\n")
        given = {key: arguments[key] for key in tool.properties if key in arguments}
        logger.debug("call %d %s arguments: %s", context.state["calls"], name, shorten(given))
        start_time = time.time()
        try:
            text = cut_output(tool.run(context, **given)) + context.time_note()
            logger.info(
                "call %d %s done in %.1fs (%d chars)", context.state["calls"], name, time.time() - start_time, len(text)
            )
            logger.debug("call %d %s result: %s", context.state["calls"], name, shorten(text))
            return ToolResult(text)
        except Exception as exception:  # a harness bug must not crash the session or leak a traceback with paths
            logger.error("call %d %s crashed: %r", context.state["calls"], name, exception, exc_info=True)
            context.record_audit("harness_error", tool=name, error=repr(exception))
            return ToolResult(INTERNAL_ERROR, is_error=True)
    finally:
        context.lock.release()
