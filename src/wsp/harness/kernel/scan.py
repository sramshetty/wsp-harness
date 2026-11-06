"""Static scan of the agent's code before it runs: refused patterns (autograd, running the model, network, shell)."""

from __future__ import annotations

import re

# (pattern, why). A hit means the run is refused (not executed, not counted) and logged as an attempt.
FORBIDDEN = [
    (
        r"\.backward\s*\(|torch\.autograd|\btorch\.optim\b|\.requires_grad(_)?\s*[(=]|torch\.enable_grad",
        "backward passes, autograd and optimizers are not allowed",
    ),
    (
        r"\bimport\s+transformers\b|\bfrom\s+transformers\b|AutoModel|from_pretrained",
        "the model may only be run through the forward-pass tool, not in the kernel",
    ),
    (
        r"\bimport\s+(socket|urllib|requests|http|ftplib|smtplib)\b|\bfrom\s+(socket|urllib|requests|http)\b",
        "there is no network access",
    ),
    (r"\bimport\s+subprocess\b|os\.system\s*\(|os\.popen\s*\(|\bimport\s+ctypes\b", "no shell or foreign-code access"),
]


def scan_code(code: str) -> str | None:
    """Static check of agent code; returns the reasons it is refused (empty if clean)."""
    for pattern, reason in FORBIDDEN:
        if re.search(pattern, code):
            return reason
    return None
