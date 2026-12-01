"""Benchmark loading. Same id/problem/answer mapping as the authors' `prepare()` in
../lm_understand-logs/exp8_math/code/evaluate.py (MIT-licensed), as a standalone loader that returns records."""

from __future__ import annotations

from wsp.types import Json

MATH500 = "HuggingFaceH4/MATH-500"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"  # the dataset version of the published baseline


def load_math500() -> list[Json]:
    """MATH-500 test split as [{id, problem, answer}], in dataset order. `id` is the dataset's `unique_id`
    (e.g. 'test/precalculus/807.json'), which is the key the authors' per-problem results use."""
    from datasets import load_dataset

    return [
        {"id": row["unique_id"], "problem": row["problem"], "answer": row["answer"]}
        for row in load_dataset(MATH500, revision=MATH500_REVISION, split="test")
    ]


def load_math500_meta() -> dict[str, Json]:
    """{id: {level, subject}} for the by-difficulty / by-subject breakdowns in the comparison step."""
    from datasets import load_dataset

    return {
        row["unique_id"]: {"level": row["level"], "subject": row["subject"]}
        for row in load_dataset(MATH500, revision=MATH500_REVISION, split="test")
    }
