"""The prompt text for the interpretability condition: the interpretation tools described after the core tools."""

from __future__ import annotations

from collections.abc import Iterable

from wsp.harness.profile import ModelProfile
from wsp.harness.tools.base import Tool

CORE_SENTENCE = "You have exactly two tools."
NEW_SENTENCE = "You have two core tools, described below, and read-only interpretation tools, described after them."
INSERT_BEFORE = "\nMETHOD."
LORA_SENTENCE = "You have two core tools, described below, and a low-rank edit tool, described after them."
BOTH_SENTENCE = "You have two core tools, described below, and further tools, described after them."


def add_interpretation_tools(prompt: str, tools: Iterable[Tool], guidance: str | None = None) -> str:
    """Return `prompt` with the interpretation tools described after the core tools.

    Args:
        prompt: a task prompt whose TOOLS section says "You have exactly two tools." and is followed by METHOD.
        tools: the interpretation tools to describe (their own descriptions are used, so the text cannot drift).
        guidance: optional text on how to use them, placed after the tool descriptions (default: none).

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
    if guidance:
        lines += ["", guidance.strip()]
    return prompt.replace(CORE_SENTENCE, NEW_SENTENCE, 1).replace(
        INSERT_BEFORE, "\n" + "\n".join(lines) + "\n" + INSERT_BEFORE, 1
    )


def add_lora_tools(prompt: str, tools: Iterable[Tool], required: bool = False, guidance: str | None = None) -> str:
    """Return `prompt` with the low-rank edit tool described after the core tools (and after the interpretation tools
    when `add_interpretation_tools` was applied first).

    Args:
        prompt: a task prompt whose TOOLS section says "You have exactly two tools." (or the interpretation wording).
        tools: the low-rank edit tools to describe.
        required: say that every edit must be made with the tool and that save_edit must not be called.
        guidance: optional text on how to use the tool, placed after its description (default: none).

    Raises:
        ValueError: the prompt does not have the expected TOOLS wording.
    """
    if INSERT_BEFORE not in prompt or (CORE_SENTENCE not in prompt and NEW_SENTENCE not in prompt):
        raise ValueError("the prompt does not have the TOOLS wording the low-rank section attaches to")
    if required:
        header = (
            "LOW-RANK EDIT TOOL (REQUIRED: in this task every edit you make must be made with `lora`. Do not call "
            "save_edit; wherever these instructions say save_edit, compute the change as a low-rank update B @ A and "
            "apply it with `lora`. It runs no model and does not use your model-call budget by itself; the result of "
            "an edit is measured like any other, with forward passes):"
        )
    else:
        header = (
            "LOW-RANK EDIT TOOL (an edit type for your own use: it runs no model and does not use your model-call "
            "budget by itself; the result of an edit is measured like any other, with forward passes):"
        )
    lines = [header]
    lines += [f"- `{tool.name}`: {tool.description}" for tool in tools]
    if guidance:
        lines += ["", guidance.strip()]
    sentence, replacement = (NEW_SENTENCE, BOTH_SENTENCE) if NEW_SENTENCE in prompt else (CORE_SENTENCE, LORA_SENTENCE)
    return prompt.replace(sentence, replacement, 1).replace(
        INSERT_BEFORE, "\n" + "\n".join(lines) + "\n" + INSERT_BEFORE, 1
    )


HOOKS_ANCHOR = "Attention probabilities and activations on generation passes are not available."


def add_hooks_description(prompt: str, profile: ModelProfile, guidance: str | None = None) -> str:
    """Return `prompt` with the hooks option of the teacher-forced request described after the two request types.

    Args:
        prompt: a task prompt with the forward-pass tool described.
        profile: the model's profile (its point names are listed).
        guidance: optional text on how hooks might be used, placed after the description (default: none).

    Raises:
        ValueError: the prompt does not have the forward-pass description the hooks attach to.
    """
    from wsp.harness.service.hooks import describe

    if HOOKS_ANCHOR not in prompt:
        raise ValueError("the prompt does not have the forward-pass wording the hooks description attaches to")
    text = "\n (c) " + describe(profile) + (("\n\n" + guidance.strip() + "\n") if guidance else "")
    return prompt.replace(HOOKS_ANCHOR, HOOKS_ANCHOR + text, 1)
