# Vendored from https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/code/evaluate.py (lines 77-102, MIT, see https://github.com/RikiyaT/lm_understand-logs/blob/main/LICENSE).
# Only change: `Q` is wsp.grading.mathqa instead of weightenv.lmo.tasks.mathqa.
from wsp.grading import mathqa as Q


def lenient_pred(text):
    """an answer given without \\boxed{} (2026-10-24, Gemma 3 270M IT writes "Final Answer: 72"): the latest phrase after
    'Final Answer', 'the answer is' or 'Answer:' that contains a number or a formula, else the last number; used only for
    the secondary, lenient score."""
    import re
    found = []
    for pat in (r"[Ff]inal [Aa]nswer\s*(?:is)?\s*[:=]?\s*\$*([^\n$]+)", r"[Tt]he (?:final )?answer is\s*[:=]?\s*\$*([^\n$]+)",
                r"\b[Aa]nswer\s*[:=]\s*\$*([^\n$]+)"):
        found += [(m.start(1), m.group(1).strip().strip("*").rstrip(".").strip()) for m in re.finditer(pat, text)]
    for _, t in sorted(found, reverse=True):
        if re.search(r"[0-9\\]", t):
            return t
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def lenient_correct(text, pred, good, answer):
    """strict grade, or (only when no \\boxed{} answer was given) the lenient answer: as written or its last number."""
    if good or pred is not None:
        return bool(good)
    lp = lenient_pred(text)
    if lp is None:
        return False
    import re
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", lp)
    return bool(Q.is_correct(lp, answer) or (nums and Q.is_correct(nums[-1].replace(",", ""), answer)))
