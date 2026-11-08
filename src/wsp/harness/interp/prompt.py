"""The prompt text for the interpretability condition: the interpretation tools described after the core tools."""

from __future__ import annotations

from collections.abc import Iterable

from wsp.harness.tools.base import Tool

CORE_SENTENCE = "You have exactly two tools."
NEW_SENTENCE = "You have two core tools, described below, and read-only interpretation tools, described after them."
INSERT_BEFORE = "\nMETHOD."


def add_interpretation_tools(prompt: str, tools: Iterable[Tool]) -> str:
    """Return `prompt` with the interpretation tools described after the core tools.

    Args:
        prompt: a task prompt whose TOOLS section says "You have exactly two tools." and is followed by METHOD.
        tools: the interpretation tools to describe (their own descriptions are used, so the text cannot drift).

    Raises:
        ValueError: the prompt does not have the expected TOOLS wording.
    """
    if CORE_SENTENCE not in prompt or INSERT_BEFORE not in prompt:
        raise ValueError("the prompt does not have the TOOLS wording the interpretation section attaches to")
    lines = [
        "INTERPRETATION TOOLS (read-only: they show what the model computes and never change weights; each call needs "
        "an explanation like the core tools; a call that runs the model counts toward your model-call budget, a "
        "lookup does not):"
    ]
    lines += [f"- `{tool.name}`: {tool.description}" for tool in tools]
    return prompt.replace(CORE_SENTENCE, NEW_SENTENCE, 1).replace(
        INSERT_BEFORE, "\n" + "\n".join(lines) + "\n" + INSERT_BEFORE, 1
    )
