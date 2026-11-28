"""The templated agent prompts (prompts/v2): one template for every task and tool condition, rendered strictly."""

import itertools
import re

import jinja2
import pytest

from wsp.harness.profile import ModelProfile
from wsp.harness.prompts import PromptConfig, is_templated, render_prompt
from wsp.harness.service.requests import FeedbackPolicy
from wsp.harness.tools import default_tools, interpretation_tools, lora_tools, screen_tools

LIMITS = {
    "budget": 61,
    "max_turns": 301,
    "max_tokens": 257,
    "n_problems": 5164,
    "max_python_runs": 302,
    "python_timeout": 903,
    "python_memory_gb": 9,
    "time_limit_minutes": None,
}
PROFILE = ModelProfile.gemma3_270m()


def render(task="task", *, hooks=False, interp=False, lora=False, screen=False, score=True, **choices):
    """Render for a run that offers the core tools plus the named extras, as the run script builds them."""
    tools = default_tools(None if score else FeedbackPolicy("exact"), PROFILE if hooks else None)
    tools += (interpretation_tools() if interp else []) + (lora_tools() if lora else [])
    tools += screen_tools() if screen else []
    return render_prompt("v2", PromptConfig(task=task, **choices), tools, LIMITS)


def test_v2_is_templated_and_v1_is_not():
    # Pins: the run script picks the renderer by the version's files, and v1 keeps its plain files.
    assert is_templated("v2") and not is_templated("v1")


@pytest.mark.parametrize("task", ["task", "repair"])
def test_every_tool_condition_renders_with_no_template_syntax_or_placeholder_left(task):
    # Pins: all 2 x 4 x 2 x 2 x 2 x 2 x 2 flag combinations render, and nothing unrendered reaches the agent.
    for score, hooks_guidance, interp, lora, required, recipes, screen in itertools.product(
        (True, False),
        (False, None, "hint", "recipe_exact"),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
        (False, True),
    ):
        text = render(
            task,
            score=score,
            hooks=hooks_guidance is not False,
            hooks_guidance=hooks_guidance or None,
            interp=interp,
            interp_guidance=interp and recipes,
            lora=lora,
            lora_required=lora and required,
            lora_guidance=lora and recipes,
            screen=screen,
        )
        assert not re.search(r"\{\{|\{%|%\}|\{[A-Z_]+\}", text) and "\n\n\n" not in text
        assert "budget of 61 passes" in text and "5164 problems" in text and "at most 257" in text


def test_a_missing_number_is_an_error_not_an_empty_string():
    # Pins: StrictUndefined: a limit the caller forgot stops the render.
    with pytest.raises(jinja2.UndefinedError):
        render_prompt("v2", PromptConfig(), default_tools(), {k: v for k, v in LIMITS.items() if k != "budget"})
    with pytest.raises(jinja2.UndefinedError):
        render_prompt("v2", PromptConfig(task="redteam"), default_tools(), {})


def test_guidance_or_a_requirement_without_its_tool_is_refused():
    # Pins: guidance is checked against the tools the run offers; unknown names are refused by the config itself.
    for flags in (
        {"hooks_guidance": "hint"},
        {"hooks": True, "hooks_guidance": "nope"},
        {"interp_guidance": True},
        {"lora_guidance": True},
        {"lora_required": True},
        {"community_maps": True},
        {"screen_guidance": True},
        {"screen": True, "screen_guidance": True},
    ):
        with pytest.raises(ValueError):
            render(**flags)
    with pytest.raises(ValueError):
        render("essay")


def test_the_repair_prompt_differs_from_the_task_prompt_only_in_the_damage_sentences():
    # Pins: one template; repair says the model is damaged and drops the sentence about what a generation pass measures.
    task, repair = render("task"), render("repair")
    assert "damaged" in repair and "damaged" not in task
    task_lines, repair_lines = task.split("\n"), repair.split("\n")
    assert len(task_lines) == len(repair_lines)
    assert [i for i, (a, b) in enumerate(zip(task_lines, repair_lines)) if a != b] == [0, 4]


@pytest.mark.parametrize("task", ["task", "repair"])
def test_the_session_rules_and_the_evaluation_recipe_are_stated(task):
    # Pins: the same rules the v1 prompts state (ending the session, the last pass, the paired-pass recipe).
    text = render(task)
    assert "that reply ends the session" in text and "Save your final edit BEFORE your last pass" in text
    assert "submit no edit" in text and "YOUR GOAL" in text and "failed attempt" in text
    assert "paired.accuracy_difference" in text and "at least about two standard errors" in text


def test_the_prompt_follows_the_forward_pass_tool_for_score_and_hooks():
    # Pins: score is described unless the tool's policy is exact-match only; hooks only when the tool enables them.
    text = render()
    assert "Each object also has prompt" in text and '(c) SCORE: {"type": "score"' in text and "HOOKS" not in text
    without = render(score=False)
    assert "SCORE" not in without and "Each object also has prompt" in without
    assert "(d) HOOKS" in render(hooks=True) and "(c) HOOKS" in render(score=False, hooks=True)
    assert "You have exactly two tools." in render_prompt("v2", PromptConfig(), [], LIMITS)  # no tools: basic text


def test_tool_sections_appear_only_when_offered_and_use_the_tools_own_descriptions():
    # Pins: the basic prompt names exactly two tools; each offered tool is described with its own text, before METHOD.
    basic = render()
    assert "You have exactly two tools." in basic
    assert not any(
        word in basic for word in ("HOOKS", "INTERPRETATION TOOLS", "LOW-RANK EDIT TOOL", "SUGGESTED", "save_spec")
    )
    full = render(
        hooks=True,
        hooks_guidance="recipe_exact",
        interp=True,
        interp_guidance=True,
        lora=True,
        lora_required=True,
        lora_guidance=True,
    )
    assert "and further tools, described after them." in full and "LOW-RANK EDIT TOOL (REQUIRED" in full
    for tool in interpretation_tools() + lora_tools():
        assert f"- `{tool.name}`: {tool.description}" in full
    order = [full.index(key) for key in ("(d) HOOKS", "INTERPRETATION TOOLS", "LOW-RANK EDIT TOOL", "\nMETHOD.")]
    assert order == sorted(order) and full.count("SUGGESTED COURSE OF ACTION") == 3
    assert "read-only interpretation tools, described" in render(interp=True)
    assert "a low-rank edit tool, described" in render(lora=True)
    screened = render(screen=True)
    assert (
        "and further tools, described after them." in screened and "save_spec(spec) (see SCREENING TOOLS)" in screened
    )
    for tool in screen_tools():
        assert f"- `{tool.name}`: {tool.description}" in screened
    assert screened.index("SCREENING TOOLS (") < screened.index("\nMETHOD.")


def test_the_red_team_prompt_renders_its_budget():
    # Pins: the red-team prompt is a template too and takes only the budget.
    text = render_prompt("v2", PromptConfig(task="redteam"), default_tools(), {"budget": 61})
    assert "budget of 61 forward passes" in text


def test_a_warm_start_is_announced_only_when_the_run_has_a_starting_edit():
    # Pins: the starting-edit paragraph, with the baseline instruction, appears before TOOLS only when configured.
    assert "STARTING POINT" not in render()
    for task in ("task", "repair"):
        text = render(task, start_edit=True)
        assert text.index("STARTING POINT") < text.index("TOOLS.") and "baseline you have to beat" in text
        assert "\n\n\n" not in text


def test_a_time_limited_run_states_its_minutes_and_no_pass_budget():
    # Pins: with a time limit the prompt gives the minutes, says passes are unlimited, and drops the budget wording.
    tools = default_tools() + screen_tools()
    text = render_prompt("v2", PromptConfig(), tools, {**LIMITS, "time_limit_minutes": 240.0})
    assert "closes 240 minutes after it starts" in text and "no limit on the number of passes" in text
    assert "budget of 61" not in text and "(61 in all)" not in text and "counts like a forward pass" not in text
    assert "Aim for the largest gain you can confirm" in text and "Aim for the largest" not in render(screen=True)


def test_community_maps_are_named_only_when_the_data_package_has_them():
    # Pins: the maps sentence points at /data/communities and its README only when configured.
    assert "/data/communities/" not in render(screen=True)
    text = render(screen=True, community_maps=True)
    assert "/data/communities/ holds neuron-community maps" in text and "/data/README.txt describes them.\n3." in text
    assert "evaluation.\n3. `forward_pass`" in render(screen=True)


def test_the_screening_recipe_follows_the_screening_tools_only_when_asked():
    # Pins: the recipe needs the screen tool and the maps, and sits after the screening tools, before METHOD.
    assert "SUGGESTED COURSE OF ACTION WITH THE SCREENING TOOLS" not in render(screen=True, community_maps=True)
    text = render(screen=True, community_maps=True, screen_guidance=True)
    recipe = text.index("SUGGESTED COURSE OF ACTION WITH THE SCREENING TOOLS")
    assert text.index("SCREENING TOOLS (") < recipe < text.index("\nMETHOD.") and "\n\n\n" not in text


def test_the_research_context_follows_the_goal_only_when_asked():
    # Pins: the context paragraph (gains are possible; prefer minimal edits) sits right after the goal, only when set.
    assert "CONTEXT. Earlier work" not in render()
    text = render(research_context=True)
    assert text.index("YOUR GOAL.") < text.index("CONTEXT. Earlier work") < text.index("SCOPE.")
    assert "\n\n\n" not in text and "prefer the smallest edit" in text


def test_the_kl_request_is_described_with_the_score_request_only():
    # Pins: the KL pass is log-prob feedback, so it is described exactly when the score request is.
    assert 'KL: {"type": "kl"' in render() and 'KL: {"type": "kl"' not in render(score=False)
