"""Stand-in for the authors' `mcqa.loop_signals`, which is NOT in their release (wsp reconstruction, not their code).

Rebuilt from the description in mathqa.loop_signals' docstring: in the last 200 words, count the 4-word positions
whose 4-gram occurs 3+ times in that window; `repetitive_end` is True when those positions are at least half of all
positions ("circling with small variations"). Details the docstring does not fix (word splitting, handling of the final
partial word, windows shorter than 4 words) are our choices: whitespace split, final word dropped as in mathqa, and
False for short windows. Used only for loop diagnostics, never for correct/incorrect grading. If we ever need exact
agreement with the authors' loop numbers, validate against their per-answer numbers first.
"""
from collections import Counter

WINDOW, N, MIN_REPEATS = 200, 4, 3


def loop_signals(text):
    w = text.split()[:-1][-WINDOW:]
    positions = len(w) - N + 1
    if positions < 1:
        return {"repetitive_end": False}
    grams = [tuple(w[i:i + N]) for i in range(positions)]
    counts = Counter(grams)
    repeated = sum(1 for g in grams if counts[g] >= MIN_REPEATS)
    return {"repetitive_end": repeated * 2 >= positions}
