"""Grading test: re-grade the authors' saved first-sample texts with our vendored grader and compare
with their saved strict grades (`correct[0]`) and extracted answers (`pred_first`). Tests the grader alone, no
generation."""

import json
import pathlib

import pytest

from wsp.grading import mathqa
from wsp.grading.lenient import lenient_correct, lenient_pred

PARTS = pathlib.Path(__file__).resolve().parents[2] / "lm_understand-logs/exp8_math/gemma_followup/eval/unedited/parts"
SHARDS = sorted(PARTS.glob("math500_s*of3"))

pytestmark = pytest.mark.skipif(not SHARDS, reason="authors' logs not found next to the repo")


@pytest.mark.parametrize("shard", SHARDS, ids=lambda p: p.name)
def test_regrade_first_samples(shard):
    per_problem = {row["id"]: row for row in json.load(open(shard / "math500_per_problem.json"))}
    rows = [json.loads(line) for line in open(shard / "math500_first_samples.jsonl")]
    assert len(rows) == 20
    # Pins: the vendored grader reproduces the authors' answers and strict grades (all 60 samples are wrong).
    for row in rows:
        pred, _ = mathqa.extract(row["text"])
        theirs = per_problem[row["id"]]
        assert pred == theirs["pred_first"], row["id"]
        assert int(mathqa.is_correct(pred, row["answer"])) == theirs["correct"][0], row["id"]


# ---- hand-written cases: cover what the authors' all-wrong samples cannot ----


@pytest.mark.parametrize(
    "pred,gold",
    [
        (r"\frac{1}{2}", "0.5"),  # fraction vs decimal
        (r"\dfrac{1}{2}", r"\frac{1}{2}"),  # \dfrac and \frac are the same
        ("(1,2)", "(1, 2)"),  # whitespace inside a tuple
        ("[0,1)", "[0, 1)"),  # interval with open end
        (r"\text{Evelyn}", "Evelyn"),  # text answers
        ("10", "10.0"),  # trailing zero
    ],
)
def test_is_correct_accepts_equivalent_forms(pred, gold):
    # Pins: math-verify (0.9.0) treats equivalent notations as equal, so is_correct() can return True.
    assert mathqa.is_correct(pred, gold)


@pytest.mark.parametrize(
    "pred,gold",
    [
        ("3", "4"),  # plain wrong number
        (r"\frac{1}{3}", "0.33"),  # 0.33 is only a rounding of 1/3 (0.333...), so it must be rejected
        ("(1,2)", "(2,1)"),  # tuple order matters
        (None, "3"),  # no boxed answer is never correct
        ("3", None),  # unparseable gold is never correct
    ],
)
def test_is_correct_rejects_wrong(pred, gold):
    # Pins: no false positives from the checker (it is strict where it should be).
    assert not mathqa.is_correct(pred, gold)


def test_extract_takes_last_box_and_handles_nesting():
    # Pins: the LAST \boxed wins, and braces are matched (a \frac inside the box does not end it early).
    pred, n_boxes = mathqa.extract(r"first \boxed{1} then \boxed{\frac{a}{b}} done")
    assert (pred, n_boxes) == (r"\frac{a}{b}", 2)


def test_extract_without_closed_box_is_none():
    # Pins: no box, or an unclosed box (e.g. a response cut at the token cap) counts as "no answer".
    assert mathqa.extract("the answer is 5")[0] is None
    assert mathqa.extract(r"so \boxed{12")[0] is None


def test_lenient_rescues_unboxed_final_answer():
    # Pins: lenient grading accepts "Final Answer: 72" when there is no box (Gemma writes this).
    assert lenient_pred("Work.\nFinal Answer: 72") == "72"
    assert lenient_correct("Work.\nFinal Answer: 72", None, False, "72")


def test_lenient_falls_back_to_last_number():
    # Pins: with no answer phrase, the last number in the text is the lenient answer.
    assert lenient_pred("we get 3 then 1,250 apples") == "1250"
    assert not lenient_correct("no numbers here", None, False, "5")


def test_lenient_never_overrides_a_boxed_answer():
    # Pins: lenient applies only when no box was given; a wrong boxed answer stays wrong.
    assert not lenient_correct(r"\boxed{3}. Final Answer: 4", "3", False, "4")
    assert lenient_correct("anything", "4", True, "4")


def test_loop_signals_flag_verbatim_repetition_only():
    # Pins: loop diagnostics fire on a repeated block at the end and stay quiet on ordinary prose.
    assert mathqa.loop_signals("intro " + "a b c d " * 100)["verbatim_loop_end"]
    assert not mathqa.loop_signals(" ".join(f"w{i}" for i in range(300)))["verbatim_loop_end"]
