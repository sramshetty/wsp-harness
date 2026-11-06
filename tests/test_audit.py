"""Tests for wsp.audit (false-arithmetic-statement screen). Each test says what it pins."""

import pytest

from wsp import audit as wsp_audit


def flags(text):
    return [equality[4] for equality in wsp_audit.equalities(text)]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("So 41 + 82 = 123.", [False]),
        ("So 41 + 82 = 124.", [True]),  # a true and a false statement
        ("$2^{16} = 256$", [True]),
        ("2^16 = 65536", [False]),  # exponents, both notations
        ("2 \\times 3 = 6 and 3 * 4 = 13", [False, True]),
        ("6 \\cdot 7 = 42", [False]),  # LaTeX and ASCII multiplication
        ("(3 + 4) * 2 = 14", [False]),
        ("-3 + 5 = 2", [False]),
        ("2 + 1 + 2 + 3 = 9", [True]),  # parentheses, a leading minus, a chain
        ("1,000 + 250 = 1,250", [False]),
        ("50 - 28 - 6 = 16", [False]),
        ("0.5 + 0.25 = 0.75", [False]),
        ("10 / 3 = 3.33", [False]),
        ("10 / 4 = 2", [True]),  # rounding to the stated decimals is not an error
        ("3 + 4 = 7 apples", [False]),
        ("so 6 * 7 = 41, then", [True]),  # a unit or word after the number does not change its truth
    ],
)
def test_equalities_classify_true_and_false(text, expected):
    # Pins: exact evaluation, with a stated rounded decimal accepted and a wrong integer flagged.
    assert flags(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "2x + 3 = 7",
        "x = 3 + 4",
        "a + b = 12",
        "y = 5",
        "5 + 3 = 8 + 0",
        "f(2) = 4",
        "x_1 + 2 = 5",
        "No equations here.",
        "n + n - 1 - 2 = 2n - 3",
        "(19 - 4)x + 1 - 81 = 15x - 79",
        "3a + 4 - 1 = 5a",  # a leading operator continuing a term, or a coefficient on the right
    ],
)
def test_non_numeric_or_ambiguous_statements_are_skipped(text):
    # Pins: statements with letters, an expression on the right, or a unit are neither true nor false (not counted).
    assert flags(text) == []


def test_summarize_reports_the_first_false_statement():
    # Pins: counts and the first false statement (position, expression, stated, exact value).
    summary = wsp_audit.summarize("We have 2 + 2 = 4, then 3 * 3 = 10, and 5 + 5 = 11.")
    assert summary["n_eq"] == 3 and summary["n_false"] == 2
    assert summary["first_false"][1] == "3 * 3" and summary["first_false"][2] == "10" and summary["first_false"][3] == 9
