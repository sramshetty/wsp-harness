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
    raw_samples.sort(key=lambda row: (row["id"], row["sample_idx"]))
    start_time = time.time()
    per_problem, total, n_correct, n_correct_lenient, n_cut, n_no_answer, tokens = defaultdict(list), 0, 0, 0, 0, 0, 0
    first = {}
    with gzip.open(os.path.join(run_path, "samples.jsonl.gz"), "wt") as file:
        for i, row in enumerate(raw_samples):
            grade_result = grade(row["text"], answers[row["id"]])
            file.write(json.dumps({**row, **grade_result}, ensure_ascii=False) + "\n")
            per_problem[row["id"]].append(grade_result["correct_strict"])
            if row["sample_idx"] == 0:
                first[row["id"]] = grade_result["pred_strict"]
            total += 1
            n_correct += grade_result["correct_strict"]
            n_correct_lenient += grade_result["correct_lenient"]
            is_cut = row["finish_reason"] == "length"
            n_cut += is_cut
            n_no_answer += grade_result["pred_strict"] is None and not is_cut  # finished without a \boxed{} answer
            tokens += row["n_tokens"]
            if (i + 1) % 200 == 0:
                print(f"graded {i + 1}/{len(raw_samples)} ({time.time() - start_time:.0f}s)", flush=True)
    json.dump(
        [{"id": k, "correct": solved, "pred_first": first.get(k)} for k, solved in per_problem.items()],
        open(os.path.join(run_path, "math500_per_problem.json"), "w"),
    )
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
    json.dump(scores, open(os.path.join(run_path, "scores.json"), "w"), indent=1)
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
