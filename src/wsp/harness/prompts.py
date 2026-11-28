"""Rendering the agent's first prompt from the Jinja templates of a prompt version (prompts/v2 and later).

One template, `task.md.j2`, covers the improvement and the repair task and every tool condition, so a sentence shared by
the variants exists once. The tool sections are rendered from the tools the run offers (their own descriptions, and the
forward-pass tool's hooks and feedback policy), so the prompt cannot drift from them; `PromptConfig` holds the few other
choices. Undefined variables are errors (`StrictUndefined`): a placeholder can never reach the agent unfilled.
prompts/v1 keeps its plain files and string splicing (`wsp.harness.interp.prompt`), unchanged, so that the earlier runs
stay reproducible."""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from wsp.harness.tools.base import Tool

PROMPTS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts"))
TASKS = {"task": ("task.md.j2", False), "repair": ("task.md.j2", True), "redteam": ("redteam.md.j2", False)}
HOOKS_GUIDANCE = ("hint", "recipe", "recipe_exact")


@dataclass(frozen=True)
class PromptConfig:
    """The choices of a prompt that are not tools. Which tools are described, whether hooks and the score request are,
    come from the tools the run offers, so the prompt cannot disagree with them."""

    task: str = "task"  # task (improve arithmetic) | repair (the model is damaged) | redteam
    hooks_guidance: str | None = None  # hint | recipe | recipe_exact: how hooks might be used
    interp_guidance: bool = False  # the suggested course of action for the interpretation tools
    lora_guidance: bool = False  # the suggested closed-form low-rank procedure
    lora_required: bool = False  # say that every edit must be made with `lora`
    start_edit: bool = False  # the run starts with an edit already in place (a warm start)
    community_maps: bool = False  # the data package holds neuron-community maps in /data/communities
    screen_guidance: bool = False  # the suggested course of action for the screening tools and the maps
    research_context: bool = False  # say that sizeable gains have been found and minimal edits are wanted

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}: use one of {sorted(TASKS)}")
        if self.hooks_guidance is not None and self.hooks_guidance not in HOOKS_GUIDANCE:
            raise ValueError(f"hooks guidance must be one of {list(HOOKS_GUIDANCE)}")


def is_templated(version: str, root: str = PROMPTS_ROOT) -> bool:
    """Whether the prompt version is written as Jinja templates (v1 is not)."""
    return os.path.exists(os.path.join(root, version, "task.md.j2"))


def render_prompt(
    version: str, config: PromptConfig, tools: Iterable[Tool], limits: dict[str, Any], root: str = PROMPTS_ROOT
) -> str:
    """The first prompt of a run.

    Args:
        version: the prompt version folder, for example "v2".
        config: the task and the guidance to add.
        tools: the tools the run offers. Tools of the `interpretation`, `edit` and `screen` sections are described
            with their own descriptions; the forward-pass tool says whether hooks are enabled and whether its feedback
            policy allows the score request.
        limits: the run's numbers: budget, max_turns, max_tokens, n_problems, max_python_runs, python_timeout and
            python_memory_gb.
        root: the folder that holds the prompt versions.

    Raises:
        ValueError: guidance or a requirement for a tool the run does not offer.
        jinja2.UndefinedError: the template uses a variable that was not given.
    """
    import jinja2

    tools = list(tools)
    interp_tools = [tool for tool in tools if tool.section == "interpretation"]
    edit_tools = [tool for tool in tools if tool.section == "edit"]
    screen_tools = [tool for tool in tools if tool.section == "screen"]
    forward = next((tool for tool in tools if tool.name == "forward_pass"), None)
    hooks_description = getattr(forward, "hooks_description", None)
    policy = getattr(forward, "policy", None)
    if config.hooks_guidance and not hooks_description:
        raise ValueError("hooks guidance needs a forward-pass tool with hooks enabled")
    if config.interp_guidance and not interp_tools:
        raise ValueError("interpretation guidance needs the interpretation tools")
    if (config.lora_guidance or config.lora_required) and not edit_tools:
        raise ValueError("low-rank guidance or requirement needs the lora tool")
    if config.screen_guidance and not (screen_tools and config.community_maps):
        raise ValueError("screening guidance needs the screen tool and the community maps")
    if config.community_maps and not screen_tools:
        raise ValueError("community maps are offered as screen candidates and need the screen tool")
    environment = jinja2.Environment(
        loader=jinja2.FileSystemLoader(os.path.join(root, version)),
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        autoescape=False,
    )
    template_name, damaged = TASKS[config.task]
    return environment.get_template(template_name).render(
        **limits,
        config=config,
        damaged=damaged,
        score=policy is None or policy.form != "exact",
        hooks_description=hooks_description,
        interp_tools=interp_tools,
        edit_tools=edit_tools,
        screen_tools=screen_tools,
    )
