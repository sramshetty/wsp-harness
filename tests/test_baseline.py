"""Re-grading a graded MATH-500 run, and the published baseline. Each test says what it pins."""

import gzip
import json
import os

import pytest

from wsp import data, evaluate

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PUBLISHED = os.path.join(ROOT, "runs", "math500-baseline")
ANSWERS = {"test/a.json": "4", "test/b.json": "7"}


def sample(problem_id, sample_index, text, finish_reason="stop"):
    return {
        "id": problem_id,
        "sample_idx": sample_index,
        "text": text,
        "finish_reason": finish_reason,
        "n_tokens": 10,
    }


def write_run(folder, graded, per_problem, scores):
    with gzip.open(folder / "samples.jsonl.gz", "wt") as file:
        file.writelines(json.dumps(record) + "\n" for record in graded)
    (folder / "math500_per_problem.json").write_text(json.dumps(per_problem))
    (folder / "scores.json").write_text(json.dumps(scores))


@pytest.fixture
def graded_run(tmp_path):
    samples = [
        sample("test/b.json", 0, "so \\boxed{8}"),
        sample("test/a.json", 1, "it keeps going", "length"),
        sample("test/a.json", 0, "so \\boxed{4}"),
        sample("test/b.json", 1, "The final answer is 7."),
    ]
    results = evaluate.grade_samples(samples, ANSWERS, log=lambda line: None)
    write_run(tmp_path, *results)
    return tmp_path, results


# Pins: scores count strict and lenient solves, cut-off answers and finished answers without a box.
def test_scores_count_each_kind_of_answer(graded_run):
    _, (graded, per_problem, scores) = graded_run
    assert [(record["id"], record["sample_idx"]) for record in graded][0] == ("test/a.json", 0)
    assert (scores["ok"], scores["ok_lenient"], scores["cut"], scores["no_answer_finished"]) == (1, 2, 1, 1)
    assert per_problem[0] == {"id": "test/a.json", "correct": [1, 0], "pred_first": "4"}


# Pins: a run graded and saved by the same code has nothing to report.
def test_regrading_an_untouched_run_finds_no_difference(graded_run):
    folder, _ = graded_run
    assert evaluate.regrade_mismatches(str(folder), ANSWERS, log=lambda line: None) == []


@pytest.mark.parametrize("changed", ["samples", "per_problem", "scores"])
# Pins: a saved result that grading does not reproduce is reported.
def test_regrading_reports_a_changed_result(graded_run, changed):
    folder, (graded, per_problem, scores) = graded_run
    if changed == "samples":
        graded[1]["correct_strict"] = 1
    elif changed == "per_problem":
        per_problem[1]["correct"] = [1, 1]
    else:
        scores["acc"] = 0.5
    write_run(folder, graded, per_problem, scores)
    assert evaluate.regrade_mismatches(str(folder), ANSWERS, log=lambda line: None)


# Pins: the published baseline grades to its published scores (needs the pinned dataset to be downloaded).
def test_the_published_baseline_regrades_to_its_scores():
    datasets = pytest.importorskip("datasets")
    try:
        rows = datasets.load_dataset(
            data.MATH500,
            revision=data.MATH500_REVISION,
            split="test",
            download_config=datasets.DownloadConfig(local_files_only=True),
        )
    except Exception:
        pytest.skip("MATH-500 is not downloaded")
    answers = {row["unique_id"]: row["answer"] for row in rows}
    assert evaluate.regrade_mismatches(PUBLISHED, answers, log=lambda line: None) == []
