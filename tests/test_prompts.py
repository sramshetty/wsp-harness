"""The agent prompts (prompts/v1): every placeholder is one run_agent fills, and the session rules are stated."""

import os
import re

import pytest

PROMPT_DIR = os.path.join(os.path.dirname(__file__), "..", "prompts", "v1")
FILLED_BY_RUN_AGENT = {
    "MAX_PYTHON_RUNS",
    "PYTHON_TIMEOUT",
    "PYTHON_MEMORY_GB",
    "N_PROBLEMS",
    "BUDGET",
    "MAX_TOKENS",
    "MAX_TURNS",
}


def read(name):
    return open(os.path.join(PROMPT_DIR, name)).read()


@pytest.mark.parametrize("name", ["task.md", "repair.md", "redteam.md"])
def test_every_placeholder_in_a_prompt_is_one_the_run_script_fills(name):
    # Pins: no {PLACEHOLDER} is left unfilled in the text the agent sees.
    assert set(re.findall(r"\{([A-Z_]+)\}", read(name))) <= FILLED_BY_RUN_AGENT


@pytest.mark.parametrize("name", ["task.md", "repair.md"])
def test_the_session_rules_are_stated_in_the_task_prompts(name):
    # Pins: a plain reply ends the session, the last pass closes it, and submitting no edit is allowed.
    text = read(name)
    assert "that reply ends the session" in text and "Save your final edit BEFORE your last pass" in text
    assert "submit no edit" in text and "never restore the original weights" not in text


@pytest.mark.parametrize("name", ["task.md", "repair.md"])
def test_the_task_prompts_say_the_goal_and_how_to_evaluate_a_candidate(name):
    # Pins: an unedited submission is called a failed attempt and the paired-pass evaluation recipe is spelled out.
    text = read(name)
    assert "YOUR GOAL" in text and "failed attempt" in text
    assert "paired.accuracy_difference" in text and "at least about two standard errors" in text
    assert "even before the budget is spent" not in text
    assert "so use big sets" in text and "Prefer the smallest edit" in text and "not yet tried to slice" in text


def test_only_the_repair_prompt_says_the_model_is_damaged():
    # Pins: the told variant is the only one that mentions damage, so the two repair runs differ only in that.
    assert "damaged" in read("repair.md") and "damaged" not in read("task.md")
