"""Measuring many candidate edits (sparse specs) on practice problems, and greedy stacking of them, for `screen`.

Each candidate is realized, guarded and rounded by `EditStore.realize_spec` exactly as `save_spec` stores it, put into
the service's edited copy only while it is measured (`HFService.applied`), and measured teacher-forced on the
evaluation prompt followed by the gold answer, paired with the current edit."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable

import numpy as np

from wsp.harness.state.edits import EditRefused

from typing import TYPE_CHECKING, Any
from wsp.types import Item, Json

if TYPE_CHECKING:
    from wsp.harness.service.hf import HFService
    from wsp.harness.state.edits import EditStore

MARGIN_CLIP = 2.0
MEASURES = ("exact", "answer_logprob", "margin")
SHOWN = 30  # candidates listed in the summary; all are in the results file
SHOWN_SKIPPED = 10

Measures = dict[str, np.ndarray]


# ---------------------------------------------------------------------------------------------------------------------
# Teacher-forced measures
# ---------------------------------------------------------------------------------------------------------------------


def measure(service: HFService, model: Any, items: list[Item], batch_tokens: int = 8192) -> Measures:
    """Per problem: answer log-prob (sum over digits), mean gold-digit margin over the best other token clipped to
    +/-MARGIN_CLIP, and 1.0 when every answer digit is the top prediction.

    The prompt is the evaluation's (`wsp.synth.score.render`, double <bos>), as in `wsp.synth.score.teacher_forced`;
    logits are computed only at the positions that predict answer digits.
    """
    import torch
    from wsp.synth import score as synth_score

    tokenizer = service.tok
    digit_ids = tokenizer.convert_tokens_to_ids(list("0123456789"))
    rows = []
    for item in items:
        prompt_ids = tokenizer(synth_score.render(tokenizer, item, service.mode), add_special_tokens=True)["input_ids"]
        rows.append((prompt_ids, [digit_ids[int(char)] for char in item["answer"]]))
    softcap = getattr(model.config, "final_logit_softcapping", None)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    results = {name: np.zeros(len(items)) for name in MEASURES}
    # longest first, so a batch's first row sets its padded width; in bfloat16 a problem's log-probs depend on its
    # batch, so the same problems are always batched the same way and only paired changes are compared
    order = sorted(range(len(items)), key=lambda index: -(len(rows[index][0]) + len(rows[index][1])))
    start = 0
    while start < len(order):
        width = len(rows[order[start]][0]) + len(rows[order[start]][1])
        batch = order[start : start + max(1, batch_tokens // width)]
        start += len(batch)
        sequences = [rows[index][0] + rows[index][1] for index in batch]
        input_ids = torch.tensor([sequence + [pad_id] * (width - len(sequence)) for sequence in sequences])
        mask = torch.tensor([[1] * len(sequence) + [0] * (width - len(sequence)) for sequence in sequences])
        with torch.inference_mode():
            hidden = model.model(input_ids=input_ids.to(service.device), attention_mask=mask.to(service.device))
            hidden = hidden.last_hidden_state
            for row, index in enumerate(batch):
                prompt_ids, answer_ids = rows[index]
                positions = torch.arange(len(prompt_ids) - 1, len(prompt_ids) - 1 + len(answer_ids))
                logits = model.lm_head(hidden[row, positions.to(hidden.device)]).float()
                if softcap:
                    logits = torch.tanh(logits / softcap) * softcap
                log_probs = torch.log_softmax(logits, -1)
                targets = torch.tensor(answer_ids, device=log_probs.device)
                gold = log_probs.gather(1, targets[:, None])[:, 0]
                others = log_probs.scatter(1, targets[:, None], float("-inf")).max(-1).values
                results["answer_logprob"][index] = float(gold.sum())
                results["margin"][index] = float((gold - others).clamp(-MARGIN_CLIP, MARGIN_CLIP).mean())
                results["exact"][index] = float(bool((log_probs.argmax(-1) == targets).all()))
    return results


def paired(after: np.ndarray, before: np.ndarray, scale: float = 1.0) -> list[float | None]:
    """[mean, standard error] of the paired change, times `scale` (no standard error for a single problem)."""
    change = (after - before) * scale
    error = round(float(change.std(ddof=1) / math.sqrt(len(change))), 4) if len(change) > 1 else None
    return [round(float(change.mean()), 4), error]


def changes(after: Measures, before: Measures, groups: np.ndarray) -> Json:
    """Paired changes pooled over the problems and per group (exact match in points)."""

    def one(mask: np.ndarray) -> Json:
        return {
            "exact_points": paired(after["exact"][mask], before["exact"][mask], 100.0),
            "answer_logprob": paired(after["answer_logprob"][mask], before["answer_logprob"][mask]),
            "margin": paired(after["margin"][mask], before["margin"][mask]),
        }

    return {
        **one(np.ones(len(groups), dtype=bool)),
        "by_operation": {group: one(groups == group) for group in sorted(set(groups))},
    }


def rank_key(change: Json) -> tuple[float, float]:
    """Order by the pooled exact change, then by the answer log-prob change (exact changes tie often)."""
    return change["exact_points"][0], change["answer_logprob"][0]


# ---------------------------------------------------------------------------------------------------------------------
# Screening and greedy stacking
# ---------------------------------------------------------------------------------------------------------------------


class Slice:
    """Problems with their operation labels and their measures under the current edit."""

    def __init__(self, service: HFService, ids: list[str]) -> None:
        self.items = [service.items[problem_id] for problem_id in ids]
        self.groups = np.array([item["op"] for item in self.items])
        self.base = measure(service, service.edit, self.items)


def run_screen(service: HFService, request: Json, store: EditStore, out_dir: str) -> Json:
    """Measure each candidate (or stack them greedily) on the request's problems; write all results to `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    originals: dict[str, np.ndarray] = {}

    def original(name: str) -> np.ndarray:
        if name not in originals:
            originals[name] = store.base.f32(name)
        return originals[name]

    def measured(spec: Any, on: Slice) -> Json | str:
        """The paired changes with `spec` applied, or why it was skipped."""
        try:
            tensors = store.realize_spec(spec, load_original=original)
        except EditRefused as refusal:
            return f"refused: {refusal}"
        if not tensors:
            return "skipped: it changes nothing"
        with service.applied(store, tensors) as model:
            return changes(measure(service, model, on.items), on.base, on.groups)

    service.sync(store)
    problems = Slice(service, request["problems"])
    if request.get("greedy"):
        validation = Slice(service, request["validate_on"]) if request.get("validate_on") else None
        result = greedy(request["candidates"], request["greedy"], measured, problems, validation)
    else:
        rows = []
        for candidate in request["candidates"]:
            outcome = measured(candidate["spec"], problems)
            rows.append({"name": candidate["name"], **({"skipped": outcome} if isinstance(outcome, str) else outcome)})
        ranked = sorted((row for row in rows if "skipped" not in row), key=rank_key, reverse=True)
        result = {"candidates": rows, "ranked": [row["name"] for row in ranked]}
    result["base"] = {"problems": len(problems.items), "exact": round(float(problems.base["exact"].mean()), 4)}
    with open(os.path.join(out_dir, "results.json"), "w") as file:
        json.dump(result, file, indent=1)
    return {"ok": True, "type": "screen", **summary(result)}


def greedy(
    candidates: list[Json],
    settings: Json,
    measured: Callable[[Any, Slice], Json | str],
    problems: Slice,
    validation: Slice | None,
) -> Json:
    """Add, step by step, the candidate whose stack ranks best on `problems`, while the pooled exact change rises and
    no operation falls below -max_group_loss points; pieces that overlap the stack are refused and skipped."""
    pool = {candidate["name"]: candidate["spec"] for candidate in candidates}
    stack: list[Json] = []
    best_gain, steps, stop = 0.0, [], "the step limit was reached"
    for _ in range(settings["steps"]):
        trials, skipped = {}, {}
        for name, spec in pool.items():
            outcome = measured(stack + spec, problems)
            if isinstance(outcome, str):
                skipped[name] = outcome
            elif (
                min(group["exact_points"][0] for group in outcome["by_operation"].values())
                < -settings["max_group_loss"]
            ):
                skipped[name] = "an operation would lose more than max_group_loss"
            else:
                trials[name] = outcome
        if not trials:
            stop = "no candidate could be added"
            break
        name = max(trials, key=lambda trial: rank_key(trials[trial]))
        if trials[name]["exact_points"][0] <= best_gain:
            stop = "no candidate raised the pooled exact change"
            break
        best_gain = trials[name]["exact_points"][0]
        stack = stack + pool.pop(name)
        step: Json = {"added": name, "pieces": len(stack), **trials[name], "skipped": skipped}
        if validation is not None:
            outcome = measured(stack, validation)
            if not isinstance(outcome, str):
                step["validation"] = outcome
        steps.append(step)
    return {"greedy": steps, "stop": stop, "stack_spec": stack}


def summary(result: Json) -> Json:
    """What the agent sees: the base, then the top candidates or the greedy steps, compactly."""

    def brief(row: Json) -> Json:
        return {
            "exact_points": row["exact_points"],
            "answer_logprob": row["answer_logprob"],
            "by_operation_exact_points": {group: value["exact_points"] for group, value in row["by_operation"].items()},
            **({"validation_exact_points": row["validation"]["exact_points"]} if "validation" in row else {}),
        }

    shown: Json = {"base": result["base"]}
    if "greedy" in result:
        shown["greedy_steps"] = [{"added": step["added"], **brief(step)} for step in result["greedy"]]
        shown["stop"] = result["stop"]
        shown["stack_pieces"] = len(result["stack_spec"])
        return shown
    rows = {row["name"]: row for row in result["candidates"]}
    shown["measured"] = len(result["ranked"])
    shown["top"] = [{"name": name, **brief(rows[name])} for name in result["ranked"][:SHOWN]]
    skipped = [row for row in result["candidates"] if "skipped" in row]
    if skipped:
        shown["skipped"] = {row["name"]: row["skipped"] for row in skipped[:SHOWN_SKIPPED]}
        shown["skipped_count"] = len(skipped)
    return shown
