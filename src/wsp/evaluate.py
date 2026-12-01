"""Stage 3: grade the raw samples of a generation run (main env, needs math-verify).

    python -m wsp.evaluate --prompts prompts.jsonl --run DIR

Reads DIR/samples_raw.jsonl.gz and writes samples.jsonl.gz (the raw record plus strict and lenient predictions and
correctness), math500_per_problem.json (the authors' format) and scores.json (the authors' field names plus
acc_lenient). Grading follows evaluate.run() in ../lm_understand-logs/exp8_math/code/evaluate.py: strict = the last
boxed
answer checked with math-verify; lenient = strict, or without a box a stated final answer or the last number."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from collections import defaultdict
from collections.abc import Callable

from wsp.grading import mathqa
from wsp.grading.lenient import lenient_correct, lenient_pred

from wsp.types import Json


def grade(text: str, answer: str) -> Json:
    """Grade one completion against the reference `answer`."""
    pred, _ = mathqa.extract(text)
    good = mathqa.is_correct(pred, answer)
    return {
        "pred_strict": pred,
        "correct_strict": int(good),
        "pred_lenient": lenient_pred(text) if pred is None else None,
        "correct_lenient": int(lenient_correct(text, pred, good, answer)),
    }


def grade_samples(
    raw_samples: list[Json],
    answers: dict[str, str],
    log: Callable[[str], None] = print,
) -> tuple[list[Json], list[Json], Json]:
    """Grade the samples of a run.

    Args:
        raw_samples: one record per sample (id, sample_idx, text, finish_reason, n_tokens).
        answers: problem id -> reference answer.
        log: receives a progress line every 200 samples.

    Returns:
        The graded records in (id, sample) order, the per-problem strict results, and the run's scores.
    """
    ordered = sorted(raw_samples, key=lambda row: (row["id"], row["sample_idx"]))
    start_time = time.time()
    graded: list[Json] = []
    solved, first = defaultdict(list), {}
    n_correct, n_correct_lenient, n_cut, n_no_answer, tokens = 0, 0, 0, 0, 0
    for i, row in enumerate(ordered):
        grade_result = grade(row["text"], answers[row["id"]])
        graded.append({**row, **grade_result})
        solved[row["id"]].append(grade_result["correct_strict"])
        if row["sample_idx"] == 0:
            first[row["id"]] = grade_result["pred_strict"]
        n_correct += grade_result["correct_strict"]
        n_correct_lenient += grade_result["correct_lenient"]
        is_cut = row["finish_reason"] == "length"
        n_cut += is_cut
        n_no_answer += grade_result["pred_strict"] is None and not is_cut  # finished without a \boxed{} answer
        tokens += row["n_tokens"]
        if (i + 1) % 200 == 0:
            log(f"graded {i + 1}/{len(ordered)} ({time.time() - start_time:.0f}s)")
    per_problem = [{"id": k, "correct": results, "pred_first": first.get(k)} for k, results in solved.items()]
    total = len(ordered)
    scores = {
        "acc": n_correct / total,
        "acc_lenient": n_correct_lenient / total,
        "n_problems": len(per_problem),
        "samples": total // max(len(per_problem), 1),
        "cut_share": n_cut / total,
        "mean_tokens": tokens / total,
        "ok": n_correct,
        "total": total,
        "cut": n_cut,
        "tokens_sum": tokens,
        "no_answer_finished": n_no_answer,
        "ok_lenient": n_correct_lenient,
    }
    return graded, per_problem, scores


def regrade_mismatches(
    run_dir: str,
    answers: dict[str, str],
    log: Callable[[str], None] = print,
) -> list[str]:
    """Grade a graded run's saved samples again and say what differs from its saved results (empty: nothing).

    Args:
        run_dir: folder with samples.jsonl.gz, math500_per_problem.json and scores.json.
        answers: problem id -> reference answer.
        log: receives progress lines.
    """
    with gzip.open(os.path.join(run_dir, "samples.jsonl.gz"), "rt") as file:
        saved = [json.loads(line) for line in file]
    graded, per_problem, scores = grade_samples(saved, answers, log)
    with open(os.path.join(run_dir, "math500_per_problem.json")) as file:
        saved_per_problem = json.load(file)
    with open(os.path.join(run_dir, "scores.json")) as file:
        saved_scores = json.load(file)
    problems = []
    if graded != saved:
        problems.append("the grades of the samples differ from samples.jsonl.gz")
    if per_problem != saved_per_problem:
        problems.append("the per-problem results differ from math500_per_problem.json")
    if scores != saved_scores:
        problems.append("the scores differ from scores.json")
    return problems


def main() -> None:
    """Command line: grade a samples file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run_path = os.path.expanduser(args.run)
    answers = {}
    for line in open(os.path.expanduser(args.prompts)):
        row = json.loads(line)
        answers[row["id"]] = row["answer"]
    raw_samples = [json.loads(line) for line in gzip.open(os.path.join(run_path, "samples_raw.jsonl.gz"), "rt")]
    graded, per_problem, scores = grade_samples(raw_samples, answers, lambda line: print(line, flush=True))
    with gzip.open(os.path.join(run_path, "samples.jsonl.gz"), "wt") as file:
        for record in graded:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    with open(os.path.join(run_path, "math500_per_problem.json"), "w") as file:
        json.dump(per_problem, file)
    with open(os.path.join(run_path, "scores.json"), "w") as file:
        json.dump(scores, file, indent=1)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
