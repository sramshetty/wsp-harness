"""Stage 4: check a graded run and compare it with the authors' unedited reference.

    python -m wsp.compare --run DIR [--out comparison.md]

Grades DIR's saved samples again against the pinned dataset and fails if anything differs from the saved results; then
compares with the authors' results when their repository is cloned next to this one. Also used by the notebook, which
holds no logic. Reads `samples.jsonl.gz` (from wsp.evaluate) and the authors' saved results.

Bootstrap intervals resample PROBLEMS (all samples of a problem stay together).
The authors saved per-problem results with STRICT grading only, so per-problem and by-level comparisons are strict.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

from wsp import data, evaluate
from wsp.types import Json

REF = pathlib.Path(__file__).resolve().parents[3] / "lm_understand-logs/exp8_math/gemma_followup/eval/unedited"

# metric -> (numerator column, denominator column) of the per-sample frame; every metric is a ratio of sums
METRICS = {
    "acc_strict": ("correct_strict", "one"),
    "acc_lenient": ("correct_lenient", "one"),
    "cut_share": ("cut", "one"),
    "mean_tokens": ("n_tokens", "one"),
    "no_answer_finished": ("no_answer_finished", "one"),
}


def load_samples(run_dir: str, text: bool = False) -> pd.DataFrame:
    """Graded samples as a DataFrame. `text` keeps the (large) answer text; token ids are always dropped."""
    rows = []
    for line in gzip.open(pathlib.Path(run_dir).expanduser() / "samples.jsonl.gz", "rt"):
        record = json.loads(line)
        record.pop("token_ids", None)
        if not text:
            record.pop("text", None)
        rows.append(record)
    df = pd.DataFrame(rows)
    df["one"] = 1
    df["cut"] = (df["finish_reason"] == "length").astype(int)
    df["no_answer_finished"] = (df["pred_strict"].isna() & (df["cut"] == 0)).astype(int)
    return df


def load_reference() -> tuple[Json, pd.DataFrame]:
    """(aggregates dict, per-problem DataFrame [id, theirs, n]) from the authors' unedited MATH-500 results."""
    merged = json.load(open(REF / "merged.json"))["math500"]
    parts = [json.load(open(part / "scores.json"))["math500"] for part in sorted((REF / "parts").glob("math500_s*of3"))]
    aggregates = {
        "acc_strict": merged["acc"],
        "acc_lenient": merged["acc_lenient"],
        "cut_share": merged["cut_share"],
        "mean_tokens": merged["mean_tokens"],
        "no_answer_finished": sum(part["no_answer_finished"] for part in parts) / sum(part["total"] for part in parts),
    }
    per_problem = []
    for part in sorted((REF / "parts").glob("math500_s*of3")):
        per_problem += json.load(open(part / "math500_per_problem.json"))
    reference = pd.DataFrame(
        {
            "id": [record["id"] for record in per_problem],
            "theirs": [np.mean(record["correct"]) for record in per_problem],
            "n": [len(record["correct"]) for record in per_problem],
            "correct": [record["correct"] for record in per_problem],
        }
    )
    return aggregates, reference


def bootstrap_ci(df: pd.DataFrame, metric: str, n_resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """(estimate, lo, hi): 95% percentile interval, resampling problems.

    Args:
        df: per-sample rows with an `id` column and the metric's numerator and denominator columns.
        metric: key of METRICS.
        n_resamples: bootstrap draws.
        seed: bootstrap seed.
    """
    num, den = METRICS[metric]
    by_problem = df.groupby("id")
    numerator, denominator = by_problem[num].sum().to_numpy(float), by_problem[den].sum().to_numpy(float)
    resample_index = np.random.default_rng(seed).integers(0, len(numerator), size=(n_resamples, len(numerator)))
    estimates = numerator[resample_index].sum(1) / denominator[resample_index].sum(1)
    return numerator.sum() / denominator.sum(), *np.percentile(estimates, [2.5, 97.5])


def aggregate_table(df: pd.DataFrame, ref_agg: Json) -> pd.DataFrame:
    """Our bootstrap CI per metric beside the authors' aggregate `ref_agg`, and whether theirs falls inside ours."""
    rows = []
    for k in METRICS:
        est, lo, hi = bootstrap_ci(df, k)
        rows.append(
            {
                "metric": k,
                "ours": est,
                "lo": lo,
                "hi": hi,
                "authors": ref_agg[k],
                "authors_in_ci": bool(lo <= ref_agg[k] <= hi),
            }
        )
    return pd.DataFrame(rows).set_index("metric")


def acceptance(table: pd.DataFrame, run_dir: str) -> list[tuple[str, bool]]:
    """The plan's acceptance checks 2-4 (check 1, the grading test, is `pytest tests/test_grading.py`)."""
    table_copy = table
    run_path = pathlib.Path(run_dir).expanduser()
    files = ["samples.jsonl.gz", "run.json", "scores.json", "math500_per_problem.json"]
    return [
        ("lenient 95% CI contains the authors' 6.8%", bool(table_copy.loc["acc_lenient", "authors_in_ci"])),
        ("strict 95% CI contains the authors' 2.75%", bool(table_copy.loc["acc_strict", "authors_in_ci"])),
        ("cut share within 3 points of 8.5%", abs(table_copy.loc["cut_share", "ours"] - 0.085) <= 0.03),
        ("mean tokens within 15% of 1,632", abs(table_copy.loc["mean_tokens", "ours"] / 1631.67 - 1) <= 0.15),
        ("run outputs saved", all((run_path / file_name).exists() for file_name in files)),
    ]


SPLITS = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]


def split_half(df: pd.DataFrame, ref_pp: pd.DataFrame, n_resamples: int = 1000, seed: int = 0) -> Json | None:
    """Model-free check of per-problem agreement. Split each side's 4 samples into two halves (all 3 ways) and correlate
    solve counts across problems: ours vs ours and theirs vs theirs are each side's noise ceiling at this resolution;
    ours vs theirs should match them if both runs share the same per-problem rates. Returns point values, plus 95%
    intervals (bootstrap over problems) for  ours_theirs - mean(ours_ours, theirs_theirs)  and  ours_ours -
    theirs_theirs.
    None unless both sides have 4 samples per problem.

    Args:
        df: our per-sample rows (needs `sample_idx` and `correct_strict`).
        ref_pp: the authors' per-problem table.
        n_resamples: bootstrap draws over problems.
        seed: bootstrap seed.
    """
    ours = df.pivot(index="id", columns="sample_idx", values="correct_strict")
    if ours.shape[1] != 4:
        return None
    theirs = pd.DataFrame(ref_pp.set_index("id")["correct"].tolist(), index=ref_pp["id"]).loc[ours.index]
    if theirs.shape[1] != 4:
        return None
    ours, theirs = ours.to_numpy(float), theirs.to_numpy(float)

    def stats(resample: np.ndarray) -> tuple[float, float, float]:
        correlation = lambda x, y: np.corrcoef(x, y)[0, 1]
        ours_vs_ours = np.mean(
            [
                correlation(ours[resample][:, list(half_a)].sum(1), ours[resample][:, list(half_b)].sum(1))
                for half_a, half_b in SPLITS
            ]
        )
        theirs_vs_theirs = np.mean(
            [
                correlation(theirs[resample][:, list(half_a)].sum(1), theirs[resample][:, list(half_b)].sum(1))
                for half_a, half_b in SPLITS
            ]
        )
        ours_vs_theirs = np.mean(
            [
                correlation(ours[resample][:, list(half_a)].sum(1), theirs[resample][:, list(half_b)].sum(1))
                for half_a, half_b in SPLITS
                for half_a, half_b in ((half_a, half_b), (half_b, half_a))
            ]
        )
        return ours_vs_ours, theirs_vs_theirs, ours_vs_theirs

    ours_vs_ours, theirs_vs_theirs, ours_vs_theirs = stats(np.arange(len(ours)))
    rng = np.random.default_rng(seed)
    bootstrap_stats = np.array([stats(rng.integers(0, len(ours), len(ours))) for _ in range(n_resamples)])
    d_cross, d_side = (
        bootstrap_stats[:, 2] - (bootstrap_stats[:, 0] + bootstrap_stats[:, 1]) / 2,
        bootstrap_stats[:, 0] - bootstrap_stats[:, 1],
    )
    return {
        "ours_ours": ours_vs_ours,
        "theirs_theirs": theirs_vs_theirs,
        "ours_theirs": ours_vs_theirs,
        "cross_minus_ceiling": (
            ours_vs_theirs - (ours_vs_ours + theirs_vs_theirs) / 2,
            *np.percentile(d_cross, [2.5, 97.5]),
        ),
        "ours_minus_theirs_self": (ours_vs_ours - theirs_vs_theirs, *np.percentile(d_side, [2.5, 97.5])),
    }


def per_problem(df: pd.DataFrame, ref_pp: pd.DataFrame) -> Json:
    """Our strict solve count per problem vs the authors' (both out of 4):
    - joint: counts of problems by (our solves, their solves), the full picture behind any correlation;
    - split: the split-half noise-ceiling test (see split_half), the right yardstick for the correlation;
    - top: the problems the two runs disagree on most."""
    ours = df.groupby("id")["correct_strict"].agg(["sum", "count"]).rename(columns={"sum": "k_ours", "count": "n_ours"})
    merged = ref_pp.drop(columns="correct").set_index("id").join(ours, how="inner")
    merged["k_theirs"] = (merged["theirs"] * merged["n"]).round().astype(int)
    merged["ours"] = merged["k_ours"] / merged["n_ours"]
    joint = pd.crosstab(merged["k_ours"], merged["k_theirs"]).reindex(index=range(5), columns=range(5), fill_value=0)
    joint.index.name, joint.columns.name = "ours: solves", "authors: solves"
    merged["gap"] = (merged["ours"] - merged["theirs"]).abs()
    largest_gaps = merged.sort_values(["gap", "k_ours", "k_theirs"], ascending=False).head(10)[["k_ours", "k_theirs"]]
    return {
        "table": merged,
        "pearson": merged["ours"].corr(merged["theirs"]),
        "spearman": merged["ours"].rank().corr(merged["theirs"].rank()),
        "joint": joint,
        "split": split_half(df, ref_pp),
        "top": largest_gaps,
        "ever": {
            "both": int(((merged.k_ours > 0) & (merged.k_theirs > 0)).sum()),
            "ours_only": int(((merged.k_ours > 0) & (merged.k_theirs == 0)).sum()),
            "authors_only": int(((merged.k_ours == 0) & (merged.k_theirs > 0)).sum()),
            "neither": int(((merged.k_ours == 0) & (merged.k_theirs == 0)).sum()),
        },
    }


def by_group(df: pd.DataFrame, ref_pp: pd.DataFrame, meta: Json, group_key: str) -> pd.DataFrame:
    """Strict accuracy by `key` ('level' or 'subject'): ours with a 95% interval vs the authors'.

    Args:
        df: our per-sample rows.
        ref_pp: the authors' per-problem table.
        meta: per-problem metadata keyed by id.
        group_key: metadata field to group by.
    """
    info = pd.DataFrame(meta).T[[group_key]]
    ours_with_info = df.join(info, on="id")
    theirs_with_info = ref_pp.join(info, on="id")
    rows = []
    for k, group_rows in sorted(ours_with_info.groupby(group_key), key=lambda kv: str(kv[0])):
        est, lo, hi = bootstrap_ci(group_rows, "acc_strict")
        rows.append(
            {
                group_key: k,
                "problems": group_rows["id"].nunique(),
                "ours": est,
                "lo": lo,
                "hi": hi,
                "authors": theirs_with_info[theirs_with_info[group_key] == k]["theirs"].mean(),
            }
        )
    return pd.DataFrame(rows).set_index(group_key)


def comparison_md(
    table: pd.DataFrame,
    checks: list[tuple[str, bool]],
    per_problem_table: Json,
    level: pd.DataFrame,
    subject: pd.DataFrame,
    run_name: str,
) -> str:
    """Render the comparison tables and check results as the Markdown report for `run_name`.

    Args:
        table: aggregate metrics (see `aggregate_table`).
        checks: (description, passed) pairs.
        per_problem_table: per-problem agreement statistics.
        level: accuracy by MATH level.
        subject: accuracy by MATH subject.
        run_name: title of the report.
    """
    format_number = lambda x: f"{x:.4f}"
    markdown = [
        f"# Baseline comparison: {run_name} vs the authors' unedited Gemma 3 270M IT (MATH-500)\n",
        "95% intervals are bootstrap over problems (all samples of a problem stay together).\n",
        "## Aggregates\n",
        table.rename(columns={"authors_in_ci": "authors in our CI"}).to_markdown(floatfmt=".4f"),
        "\n## Acceptance checks (2-4; check 1 is tests/test_grading.py)\n",
    ]
    markdown += [f"- [{'x' if passed else ' '}] {name}" for name, passed in checks]
    split = per_problem_table["split"]
    markdown += [
        "\n## Per problem (strict, solves out of 4)\n",
        f"Pearson {format_number(per_problem_table['pearson'])}, Spearman "
        f"{format_number(per_problem_table['spearman'])} between our and their "
        "solve rates.\n",
    ]
    if split:
        cross_minus_ceiling, cross_lower, cross_upper = split["cross_minus_ceiling"]
        self_difference, self_lower, self_upper = split["ours_minus_theirs_self"]
        markdown += [
            "Split-half noise ceiling (each side's 4 samples split into 2+2; correlation of solve counts across "
            "problems):",
            f"- ours vs ours {format_number(split['ours_ours'])}, authors vs authors "
            f"{format_number(split['theirs_theirs'])}, ours vs authors "
            f"{format_number(split['ours_theirs'])}",
            f"- ours-vs-authors minus the mean of the two ceilings: {format_number(cross_minus_ceiling)} (95% CI "
            f"{format_number(cross_lower)} to {format_number(cross_upper)}); about 0 "
            "means the two "
            f"runs agree as much as noise allows",
            f"- ours-ours minus authors-authors: {format_number(self_difference)} (95% CI {format_number(self_lower)} "
            f"to {format_number(self_upper)}): is one run more "
            "self-consistent?\n",
        ]
    markdown += [
        f"Ever solved: both {per_problem_table['ever']['both']}, ours only {per_problem_table['ever']['ours_only']}, "
        "authors only "
        f"{per_problem_table['ever']['authors_only']}, neither {per_problem_table['ever']['neither']}.\n",
        "Problems by (our solves, their solves):\n",
        per_problem_table["joint"].to_markdown(),
        "\nLargest disagreements:\n",
        per_problem_table["top"].to_markdown(),
        "\n## By level (strict)\n",
        level.astype({"problems": str}).to_markdown(floatfmt=".4f"),
        "\n## By subject (strict)\n",
        subject.astype({"problems": str}).to_markdown(floatfmt=".4f"),
    ]
    return "\n".join(markdown) + "\n"


def main() -> None:
    """Command line: re-grade a run and compare it with the authors' results."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="a graded run folder (samples.jsonl.gz, scores.json, ...)")
    parser.add_argument("--out", help="write the comparison report to this Markdown file")
    args = parser.parse_args()
    run_dir = os.path.expanduser(args.run)
    answers = {row["id"]: row["answer"] for row in data.load_math500()}
    problems = evaluate.regrade_mismatches(run_dir, answers)
    if problems:
        sys.exit("re-grading MISMATCH:\n" + "\n".join(problems))
    print("re-grading: matches the saved grades and scores")
    if not REF.exists():
        sys.exit(f"no comparison: the authors' results are not at {REF} (see REPLICATE.md)")
    samples = load_samples(run_dir)
    reference_aggregates, reference = load_reference()
    table = aggregate_table(samples, reference_aggregates)
    print(table.to_markdown(floatfmt=".4f"))
    if args.out:
        meta = data.load_math500_meta()
        report = comparison_md(
            table,
            acceptance(table, run_dir),
            per_problem(samples, reference),
            by_group(samples, reference, meta, "level"),
            by_group(samples, reference, meta, "subject"),
            os.path.basename(os.path.normpath(run_dir)),
        )
        with open(os.path.expanduser(args.out), "w") as file:
            file.write(report)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
