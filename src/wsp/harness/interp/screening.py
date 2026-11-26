"""Measuring candidate edits: teacher-forced scores and greedy exact match of practice problems under an edit,
paired changes with standard errors, collateral KL on ordinary text, and the selection /
validation evaluation per operation."""

from typing import Any
from wsp.synth import score as synth_score
import math
import numpy as np
import random
import torch
from wsp.harness.interp import attribution, encoding, neuron_edits


def mean_se(values: list[float]) -> tuple[float, float]:
    """Mean and standard error."""
    if len(values) < 2:
        return (values[0] if values else float("nan")), float("nan")
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return mean, math.sqrt(variance / len(values))


def share_at_least(values: list[float], threshold: float) -> float:
    """Share of values at or above `threshold`."""
    return sum(value >= threshold for value in values) / len(values) if values else float("nan")


def score(
    ablator: neuron_edits.Ablator,
    problems: list[dict],
) -> dict[str, np.ndarray]:
    """Teacher-forced scores under the ablator's current edit.

    Args:
        ablator: the hooked model, with the edit set.
        problems: encoded problems.

    Returns:
        `gold` (gold log-prob per digit, flat over problems), `right` (per digit, the top prediction is the gold digit)
        and `exact` (per problem, every digit right).
    """
    outputs = ablator.log_probs(encoding.problem_rows(problems))
    gold, right, exact = [], [], []
    for problem, log_probs in zip(problems, outputs, strict=True):
        targets = torch.tensor(
            [problem["ids"][position + 1] for position in problem["positions"]], device=log_probs.device
        )
        digit_gold = log_probs.gather(1, targets[:, None])[:, 0]
        digit_right = log_probs.argmax(-1) == targets
        gold.extend(digit_gold.tolist())
        right.extend(digit_right.tolist())
        exact.append(bool(digit_right.all()))
    return {"gold": np.array(gold), "right": np.array(right), "exact": np.array(exact, dtype=float)}


def compare(base: dict[str, np.ndarray], edited: dict[str, np.ndarray]) -> dict[str, Any]:
    """Changes from the base scores: gold log-prob (all digits, base-right digits, base-wrong digits) and exact rate
    (points)."""
    gold_change = edited["gold"] - base["gold"]
    return {
        "gold": paired(gold_change),
        "gold_on_right": paired(gold_change[base["right"]]),
        "gold_on_wrong": paired(gold_change[~base["right"]]),
        "exact_points": tuple(100 * value for value in paired(edited["exact"] - base["exact"])),
    }


def run_edit(
    ablator: neuron_edits.Ablator,
    problems: list[dict],
    base: dict[str, np.ndarray],
    neurons: list[int],
    factor: float,
) -> dict[str, Any]:
    """Score one edit (these neurons scaled by `factor`) against the base."""
    ablator.set_scaled(neurons, factor)
    try:
        return compare(base, score(ablator, problems))
    finally:
        ablator.set_scaled([], 1.0)


def paired(change: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of paired changes."""
    if len(change) < 2:
        return float(change.mean()) if len(change) else float("nan"), float("nan")
    return float(change.mean()), float(change.std(ddof=1) / math.sqrt(len(change)))


def random_like(
    combination: dict[int, float],
    width: int,
    generator: random.Random,
) -> dict[int, float]:
    """A random combination with the same number of neurons per layer and scale, disjoint from the original."""
    taken = set(combination)
    by_layer_and_factor: dict[tuple[int, float], int] = {}
    for neuron, factor in combination.items():
        key = (neuron // width, factor)
        by_layer_and_factor[key] = by_layer_and_factor.get(key, 0) + 1
    chosen: dict[int, float] = {}
    for (layer, factor), count in by_layer_and_factor.items():
        pool = [layer * width + index for index in range(width) if layer * width + index not in taken]
        for neuron in generator.sample(pool, count):
            chosen[neuron] = factor
            taken.add(neuron)
    return chosen


@torch.no_grad()
def generation_exact(
    model: Any,
    tokenizer: Any,
    ablator: neuron_edits.Ablator,
    items: list[dict],
    combination: dict[int, float],
    batch_size: int,
    max_new_tokens: int,
) -> np.ndarray:
    """Strict exact match (1/0 per item) of greedy prefill-mode generation under a combination, graded as the evaluator
    grades (`wsp.synth.score.grade`); prompts carry the double <bos> of the project's scoring."""
    tokenizer.padding_side = "left"
    ablator.set_factors(combination)
    results: list[float] = []
    try:
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            prompts = [synth_score.render(tokenizer, item, "prefill") for item in batch]
            encoded = tokenizer(prompts, add_special_tokens=True, padding=True, return_tensors="pt").to(ablator.device)
            output = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            texts = tokenizer.batch_decode(output[:, encoded["input_ids"].shape[1] :], skip_special_tokens=True)
            results.extend(synth_score.grade(item, text, "prefill")["exact_strict"] for item, text in zip(batch, texts))
    finally:
        ablator.set_factors({})
    return np.array(results, dtype=float)


def text_kl(
    ablator: neuron_edits.Ablator,
    text_rows: list[tuple[list[int], list[int], int | None]],
    base_text: list[torch.Tensor],
    combination: dict[int, float],
) -> float:
    """Mean next-token KL(base || edited) over every position of the ordinary texts."""
    ablator.set_factors(combination)
    try:
        edited = ablator.log_probs(text_rows)
    finally:
        ablator.set_factors({})
    values = [(before.exp() * (before - after)).sum(-1) for before, after in zip(base_text, edited, strict=True)]
    return float(torch.cat(values).mean())


def evaluate_operations(
    ablator: neuron_edits.Ablator,
    problems: dict[str, list[dict]],
    base: dict[str, dict[str, np.ndarray]],
    combination: dict[int, float],
) -> dict[str, dict[str, Any]]:
    """Teacher-forced changes per operation and pooled over all items (key "all")."""
    ablator.set_factors(combination)
    try:
        edited = {operation: score(ablator, items) for operation, items in problems.items()}
    finally:
        ablator.set_factors({})
    results = {operation: compare(base[operation], edited[operation]) for operation in problems}
    pooled_base = {
        key: np.concatenate([base[operation][key] for operation in problems]) for key in ("gold", "right", "exact")
    }
    pooled_edited = {
        key: np.concatenate([edited[operation][key] for operation in problems]) for key in ("gold", "right", "exact")
    }
    results["all"] = compare(pooled_base, pooled_edited)
    return results


def merge(combination: dict[int, float], piece: dict[int, float]) -> dict[int, float] | None:
    """The combination with the piece added, or None when they scale a shared neuron differently."""
    if any(neuron in combination and combination[neuron] != factor for neuron, factor in piece.items()):
        return None
    return {**combination, **piece}


def evaluate(
    ablator: neuron_edits.Ablator,
    problems: list[dict],
    base: dict[str, np.ndarray],
    combination: dict[int, float],
) -> dict[str, Any]:
    """Teacher-forced changes from the base under a combination."""
    ablator.set_factors(combination)
    try:
        return compare(base, score(ablator, problems))
    finally:
        ablator.set_factors({})


def measure_objective(
    ablator: neuron_edits.Ablator,
    problems: dict[str, list[dict]],
    kind: str,
    clip: float,
) -> float:
    """J of the current model: the mean per-digit objective within each operation, averaged over operations."""
    means = []
    for items in problems.values():
        outputs = ablator.log_probs(encoding.problem_rows(items))
        values = []
        for problem, log_probs in zip(items, outputs, strict=True):
            targets = torch.tensor([problem["ids"][q + 1] for q in problem["positions"]], device=log_probs.device)
            values.append(attribution.unit_objective(log_probs, targets, kind, clip))
        means.append(float(torch.cat(values).mean()))
    return float(np.mean(means))


def pooled_change(edited: dict[str, np.ndarray], base: dict[str, np.ndarray], ops: list[str]) -> tuple[float, float]:
    """Paired exact-rate change in points, pooled over operations."""
    return paired(100 * (np.concatenate([edited[op] for op in ops]) - np.concatenate([base[op] for op in ops])))
