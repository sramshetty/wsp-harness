"""Practice problems as teacher-forced rows: token ids, the positions that predict answer digits, and the units
(one answer digit each) the community and screening code reads; plus the per-operation selection / validation halves."""

from typing import Any
from wsp.synth import data as synth_data
from wsp.synth import score as synth_score
import random


def text_units(tokenizer: Any, texts: tuple[str, ...] | list[str]) -> list[dict]:
    """Ordinary texts as attribution problems: every position after the first predicts the next token."""
    problems = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=not text.startswith("<bos>"))["input_ids"]
        problems.append({"item": {"op": "text"}, "ids": ids, "positions": list(range(1, len(ids) - 1))})
    return problems


def encode_all(tokenizer: Any, items: list[dict]) -> list[dict]:
    """The problems that tokenize cleanly, each with its ids and digit positions."""
    problems = []
    for item in items:
        encoded = encode(tokenizer, item)
        if encoded is not None:
            problems.append({"item": item, "ids": encoded[0], "positions": encoded[1]})
    return problems


def unit_rows(
    problems: list[dict],
    units: list[dict],
    unit_ids: list[int],
    ablate_at: str,
) -> tuple[list[tuple[list[int], list[int], int | None]], list[tuple[int, int]]]:
    """Forward-pass rows for some units and where each unit's log-probs land.

    Args:
        problems: encoded test problems.
        units: the test units.
        unit_ids: indexes into `units` to measure.
        ablate_at: "all" (one row per problem, every position ablated) or "digit" (one row per unit, ablated only at
            the position that predicts its digit).

    Returns:
        (rows for `Ablator.log_probs`, for each unit id in order its (row, read index)).
    """
    rows: list[tuple[list[int], list[int], int | None]] = []
    where: list[tuple[int, int]] = []
    row_of_problem: dict[int, int] = {}
    for unit_id in unit_ids:
        unit = units[unit_id]
        problem = problems[unit["problem"]]
        position = unit_position(problem, unit)
        if ablate_at == "digit":
            where.append((len(rows), 0))
            rows.append((problem["ids"], [position], position))
            continue
        if unit["problem"] not in row_of_problem:
            row_of_problem[unit["problem"]] = len(rows)
            rows.append((problem["ids"], [], None))
        row = row_of_problem[unit["problem"]]
        where.append((row, len(rows[row][1])))
        rows[row][1].append(position)
    return rows, where


def unit_position(problem: dict, unit: dict) -> int:
    """The position that predicts the unit's digit."""
    return problem["positions"][len(problem["positions"]) - 1 - unit["place"]]


def encode(tokenizer: Any, item: dict) -> tuple[list[int], list[int]] | None:
    """Token ids of the evaluation prompt plus the correct answer, and the positions that predict its digits.

    Args:
        tokenizer: the model's tokenizer.
        item: a dev problem.

    Returns:
        (ids, positions), or None when the answer does not tokenize one digit per token.
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": item["question"]}], tokenize=False, add_generation_prompt=True
    )
    text += synth_score.equation_prefix(item)
    prefix_length = len(tokenizer(text, add_special_tokens=True)["input_ids"])
    ids = tokenizer(text + str(item["answer"]), add_special_tokens=True)["input_ids"]
    digits = len(str(item["answer"]))
    if len(ids) != prefix_length + digits:
        return None
    return ids, [prefix_length - 1 + offset for offset in range(digits)]


def problem_rows(problems: list[dict]) -> list[tuple[list[int], list[int], int | None]]:
    """One row per problem reading every digit position."""
    return [(problem["ids"], problem["positions"], None) for problem in problems]


def build_halves(
    tokenizer: Any,
    operations: list[str],
    seed: int,
) -> dict[str, tuple[list[dict], list[dict]]]:
    """Per operation, its dev problems shuffled with `seed` and split into (selection, validation) halves. With one
    operation this rebuilds exactly the halves of `community_edits.py` run on that operation."""
    halves = {}
    for operation in operations:
        problems = encode_all(tokenizer, [item for item in synth_data.load("v1", "dev") if item["op"] == operation])
        random.Random(seed).shuffle(problems)
        halves[operation] = (problems[: len(problems) // 2], problems[len(problems) // 2 :])
    return halves
