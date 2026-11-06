"""Repository conventions that a formatter cannot check: what comments and docstrings may refer to. Each test says what
it pins."""

import glob
import io
import os
import re
import tokenize

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SKIPPED = {"scripts/mutation_test.py", "tests/test_conventions.py"}  # mutant ids are the point of the first one
MUTABLE_REFERENCE = re.compile(r"\bD\d{1,2}\b|\bmutants? [A-Z]\d+|\bphase \d\b|\bphase-\d\b")


def python_files():
    for pattern in ("src/**/*.py", "scripts/*.py", "tests/**/*.py"):
        for path in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
            relative = os.path.relpath(path, ROOT)
            if relative not in SKIPPED:
                yield relative, open(path).read()


def comments_and_docstrings(source):
    """(line number, text) of every comment and triple-quoted string, one entry per physical line."""
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT or (token.type == tokenize.STRING and token.string[:3] in ('"""', "'''")):
            for offset, line in enumerate(token.string.split("\n")):
                yield token.start[0] + offset, line


def test_comments_and_docstrings_do_not_cite_decisions_phases_or_mutants():
    # Pins: decision numbers (D11), phase numbers and mutant ids change, so code explains the behaviour instead.
    found = [
        f"{path}:{number}: {line.strip()[:100]}"
        for path, source in python_files()
        for number, line in comments_and_docstrings(source)
        if MUTABLE_REFERENCE.search(line)
    ]
    assert not found, "comments must say what the code does, not cite decision/phase/mutant numbers:\n" + "\n".join(
        found
    )


def test_every_pins_comment_is_a_single_line():
    # Pins: a test says what it pins in one line (at most 120 columns, which the formatter's line length already caps).
    found = []
    for path, source in python_files():
        if not path.startswith("tests/"):
            continue
        lines = source.split("\n")
        for number, line in enumerate(lines):
            if (
                line.lstrip().startswith("# Pins")
                and number + 1 < len(lines)
                and lines[number + 1].lstrip().startswith("#")
            ):
                found.append(f"{path}:{number + 1}: {line.strip()[:100]}")
    assert not found, "write the pinned behaviour in one line:\n" + "\n".join(found)
