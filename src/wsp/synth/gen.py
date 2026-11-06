"""Synthetic arithmetic items: standard library only, fully seeded, no model needed.

An item is a question with a known integer answer. Items are grouped in cells = (operation, operand digit counts,
carry bin) and sampled uniformly over operand pairs within a cell (multiples-of-10 multipliers are down-weighted).
Carries come from digit-sum identities, with s(n) the digit sum:
    add  (s(a) + s(b) - s(a+b)) / 9     sub  (s(a-b) + s(b) - s(a)) / 9     mul  (s(a) s(b) - s(ab)) / 9, binned
tests/test_synth_gen.py checks them against a digit-by-digit simulation.
Formats: 'bare' ("47 + 86 =") and 'word' (a story from a template pool; 25% of each split, reusing the operands of a
bare item). Operand display order is random for add/mul (`flipped`); `a`, `b` stay canonical.
Splits are drawn jointly per cell so they are disjoint at the problem level; the transfer splits use held-back
templates (T1) or out-of-range cells (T2).

    python -m wsp.synth.gen pilot --per-cell 50 --seed 0 --out ~/wsp_runs/synth_pilot"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from collections.abc import Iterable
from typing import Any
from wsp.types import Item, Json

Cell = tuple[str, tuple[int, int], str]  # (operation, (digits of a, digits of b), carry bin)
OPSYM = {"add": "+", "sub": "-", "mul": "×"}
COMMUTATIVE = {"add", "mul"}
WORD_FRAC = 0.25
# Multiples of 10 as a 2-digit multiplier are nearly trivial and fill the low-carry cells (21% of 2-digit-multiplier
# items in the first pilot, 10% by chance), so each is kept with probability TEN_KEEP: present but rare.
TEN_KEEP = 0.2
MUL_BINS = [(0, 0, "0"), (1, 3, "1-3"), (4, 8, "4-8"), (9, 15, "9-15"), (16, 10**9, "16+")]

# six templates per operation: indices 0-3 for dev / held-out, 4-5 held back for the transfer split (provisional)
TEMPLATES = {
    "add": [
        "Maya has {a} stickers and gets {b} more. How many stickers does she have now?",
        "A shop sold {a} apples in the morning and {b} apples in the afternoon. How many apples did it sell in total?",
        "There are {a} red marbles and {b} blue marbles in a bag. How many marbles are in the bag?",
        "A library has {a} books on one shelf and {b} books on another. How many books are on the two shelves "
        "together?",
        "A train carried {a} passengers on Monday and {b} on Tuesday. How many passengers did it carry on the two "
        "days?",
        "Sam walked {a} steps before lunch and {b} steps after lunch. How many steps did he walk in all?",
    ],
    "sub": [
        "Maya has {a} stickers and gives away {b}. How many stickers does she have left?",
        "A shop had {a} apples and sold {b} of them. How many apples are left?",
        "A bag holds {a} marbles, and {b} of them are blue. How many are not blue?",
        "A library owns {a} books, and {b} are checked out. How many books are still on the shelves?",
        "A train had {a} seats, and {b} were taken. How many seats are free?",
        "Sam needs to walk {a} steps today and has done {b}. How many steps are left?",
    ],
    "mul": [
        "Maya buys {b} packs of stickers with {a} stickers in each pack. How many stickers does she buy?",
        "A shop sells {b} boxes with {a} apples in each box. How many apples is that?",
        "A bag has {a} marbles, and there are {b} bags. How many marbles are there?",
        "A shelf holds {a} books, and a library has {b} shelves. How many books fit on all the shelves?",
        "A train makes {b} trips carrying {a} passengers each trip. How many passengers is that in total?",
        "Sam walks {a} steps every day for {b} days. How many steps is that?",
    ],
}
TRAIN_T, HELD_T = [0, 1, 2, 3], [4, 5]


def ds(number: int) -> int:
    """Digit sum of `number`."""
    return sum(map(int, str(number)))


def carries(operation: str, operand_a: int, operand_b: int) -> int:
    """Carry count (add), borrow count (sub, a > b) or total carry value (mul). Exact by the identities above."""
    if operation == "add":
        total = ds(operand_a) + ds(operand_b) - ds(operand_a + operand_b)
    elif operation == "sub":
        total = ds(operand_a - operand_b) + ds(operand_b) - ds(operand_a)
    elif operation == "mul":
        total = ds(operand_a) * ds(operand_b) - ds(operand_a * operand_b)
    else:
        raise ValueError(operation)
    assert total % 9 == 0 and total >= 0, (operation, operand_a, operand_b)
    return total // 9


def carry_bin(operation: str, carry_value: int) -> str:
    """Bucket name of a carry value: named ranges for multiplication, the count itself otherwise."""
    if operation == "mul":
        return next(name for low, high, name in MUL_BINS if low <= carry_value <= high)
    return str(carry_value)


def answer(operation: str, operand_a: int, operand_b: int) -> int:
    """The correct result of `operation` on the operands."""
    return {"add": operand_a + operand_b, "sub": operand_a - operand_b, "mul": operand_a * operand_b}[operation]


def operand_range(operation: str, which: str, ndigits: int) -> tuple[int, int]:
    """Inclusive range of an operand with exactly `ndigits` digits. One-digit operands are 2-9: 0 and 1 are trivial and
    "1 stickers" reads wrongly in the word problems."""
    if ndigits == 1:
        return 2, 9
    return 10 ** (ndigits - 1), 10**ndigits - 1


def all_cells() -> list[Cell]:
    """Candidate cells (op, (digits_a, digits_b), carry_bin). Some multiplication cells may turn out empty."""
    cells = []
    for n_digits in range(1, 6):
        cells += [("add", (n_digits, n_digits), str(carries)) for carries in range(0, n_digits + 1)]
        cells += [("sub", (n_digits, n_digits), str(carries)) for carries in range(0, n_digits)]
    # multiplication shapes keep digits(a) >= digits(b): (1, 2) would be the same commutative problems as (2, 1)
    for n_digits, multiplier_digits in [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (4, 1), (4, 2)]:
        # a 1-digit x 1-digit product carries at most 8 in total, so its two highest bins are empty by construction
        cells += [
            ("mul", (n_digits, multiplier_digits), name)
            for _, _, name in (MUL_BINS[:3] if (n_digits, multiplier_digits) == (1, 1) else MUL_BINS)
        ]
    return cells


def t2_cells() -> list[Cell]:
    """Out-of-range cells, used ONLY by the transfer split T2 (digit counts and shapes the dev / held-out splits never
    contain):
    6-digit add/sub, and multiplication 3x3 and 5x2. They reuse the in-range carry bins (the carry-total spread of 3x3
    and 5x2 is
    close to the in-range 4x2: 59-64% of products fall in the top bin, against 50%)."""
    cells = [("add", (6, 6), str(carries)) for carries in range(0, 7)] + [
        ("sub", (6, 6), str(carries)) for carries in range(0, 6)
    ]
    for shape in [(3, 3), (5, 2)]:
        cells += [("mul", shape, name) for _, _, name in MUL_BINS]
    return cells


CELL_SETS = {"default": all_cells, "t2": t2_cells}


def cell_name(cell: Cell) -> str:
    """Readable name of a (operation, digit-sizes, ...) cell."""
    operation, (digits_a, digits_b), carry_bin_name = cell
    return f"{operation}|{digits_a}x{digits_b}|c{carry_bin_name}"


def problem_key(operation: str, operand_a: int, operand_b: int) -> tuple[Any, ...]:
    """Unique key of a problem, used to keep splits disjoint."""
    return (operation,) + (
        tuple(sorted((operand_a, operand_b))) if operation in COMMUTATIVE else (operand_a, operand_b)
    )


def sample_cell(
    cell: Cell, n_problems: int, rng: random.Random, exclude: Iterable[tuple[Any, ...]] = ()
) -> list[tuple[int, int]]:
    """Up to `n` distinct problems uniformly from a cell (rejection sampling over uniform operand pairs). Fewer than n
    means the cell is smaller than n (or very rare); the caller records that.

    Args:
        cell: (operation, digit sizes, carry bucket).
        n_problems: how many to draw.
        rng: random source.
        exclude: problem keys already used.
    """
    operation, (digits_a, digits_b), carry_bin_name = cell
    (a_low, a_high), (b_low, b_high) = operand_range(operation, "a", digits_a), operand_range(operation, "b", digits_b)
    seen, tries = set(exclude), 0
    problems: list[tuple[int, int]] = []
    while len(problems) < n_problems and tries < 400 * n_problems + 20000:
        tries += 1
        operand_a, operand_b = rng.randint(a_low, a_high), rng.randint(b_low, b_high)
        if operation == "sub" and operand_a <= operand_b:
            continue
        if operation == "mul" and digits_b == 2 and operand_b % 10 == 0 and rng.random() >= TEN_KEEP:
            continue
        k = problem_key(operation, operand_a, operand_b)
        if k in seen or carry_bin(operation, carries(operation, operand_a, operand_b)) != carry_bin_name:
            continue
        seen.add(k)
        problems.append((operand_a, operand_b))
    return problems


def _item(
    split: str,
    cell: Cell,
    operand_a: int,
    operand_b: int,
    item_format: str,
    template: int | None = None,
    flipped: bool = False,
) -> Item:
    """`a`, `b` are the canonical operands (kept for the deduplication key); for add/mul `flipped` shows them as (b, a),
    so
    the question does not always lead with the longer operand."""
    operation = cell[0]
    shown_first, shown_second = (operand_b, operand_a) if flipped else (operand_a, operand_b)
    question = (
        f"{shown_first} {OPSYM[operation]} {shown_second} ="
        if item_format == "bare"
        else TEMPLATES[operation][template].format(a=shown_first, b=shown_second)  # type: ignore[index]  # word items have one
    )
    return {
        "id": f"{operation}:{operand_a}:{operand_b}:" + ("bare" if item_format == "bare" else f"w{template}"),
        "split": split,
        "op": operation,
        "a": operand_a,
        "b": operand_b,
        "answer": str(answer(operation, operand_a, operand_b)),
        "digits_a": cell[1][0],
        "digits_b": cell[1][1],
        "carries": carries(operation, operand_a, operand_b),
        "carry_bin": cell[2],
        "cell": cell_name(cell),
        "format": item_format,
        "template": template,
        "flipped": flipped,
        "question": question,
    }


_CLASSES: list[dict[str, str]] = []


def cell_classes() -> dict[str, str]:
    """{cell name: 'informative' | 'floor' | 'ceiling'} from the unedited model's pilot (cell_classes.json, next to this
    module)."""
    if not _CLASSES:
        _CLASSES.append(
            json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cell_classes.json")))["classes"]
        )
    return _CLASSES[0]


def _n_for(spec: Json, cell: Cell) -> int:
    """Items per cell for a spec whose `n` is an int (every cell) or {'informative': n1, 'guard': n2} (floor and ceiling
    cells are
    'guard'). A cell without a class entry is an error, not a silent skip: stale classes must not pass."""
    n_requested = spec["n"]
    if not isinstance(n_requested, dict):
        return n_requested
    cell_class = cell_classes()[cell_name(cell)]
    return n_requested.get("informative" if cell_class == "informative" else "guard", 0)


SPEC_DEFAULTS = {"n": 0, "word_frac": WORD_FRAC, "paired": False, "templates": "train", "cells": "default"}


def _spec(name: str, size_or_spec: Any) -> Json:
    spec = dict(SPEC_DEFAULTS)
    if name == "transfer":  # backward-compatible: the plain 'transfer' split uses held-back templates
        spec["templates"] = "held"
    spec.update(size_or_spec if isinstance(size_or_spec, dict) else {"n": size_or_spec})
    return spec


def build_splits(seed: int, specs: dict[str, Any]) -> tuple[dict[str, list[Item]], list[Json]]:
    """Build all splits jointly per cell, so they are disjoint at the problem level.

    Args:
        seed: random seed.
        specs: {split: n} or {split: {n, word_frac, paired, templates, cells}}. n is an int per cell or
            {'informative': n1, 'guard': n2}; paired=True gives every problem as a bare and a word item; templates is
            'train' (0-3) or 'held' (4-5, unseen wording); cells is 'default' or 't2' (out-of-range cells).

    Returns:
        ({split: [items]}, per-cell report)"""
    split_specs = {
        split_name: _spec(split_name, size_or_spec) for split_name, size_or_spec in specs.items()
    }  # n: int, or {'informative': n1, 'guard': n2}
    cells, seen = [], set()
    for which in dict.fromkeys(size_or_spec["cells"] for size_or_spec in split_specs.values()):
        for cell_definition in CELL_SETS[which]():
            if cell_definition not in seen:
                seen.add(cell_definition)
                cells.append((cell_definition, which))
    splits: dict[str, list[Item]] = {split_name: [] for split_name in split_specs}
    report: list[Json] = []
    for cell, which in cells:
        ncell = {
            split_name: _n_for(size_or_spec, cell)
            for split_name, size_or_spec in split_specs.items()
            if size_or_spec["cells"] == which
        }
        active = [split_name for split_name, n in ncell.items() if n > 0]
        if not active:
            continue
        rng = random.Random(f"{seed}|{cell_name(cell)}")
        n_words = {
            split_name: ncell[split_name]
            if split_specs[split_name]["paired"]
            else round(split_specs[split_name]["word_frac"] * ncell[split_name])
            for split_name in active
        }
        need = {
            split_name: ncell[split_name] - (0 if split_specs[split_name]["paired"] else n_words[split_name])
            for split_name in active
        }  # distinct operand pairs per split
        pairs = sample_cell(cell, sum(need.values()), rng)
        if not pairs:
            continue
        if len(pairs) < sum(need.values()):  # small cell: share what exists, proportionally
            total_needed = sum(need.values())
            take = {split_name: len(pairs) * need[split_name] // total_needed for split_name in need}
            for split_name in need:  # hand out the remainder in split order
                if sum(take.values()) < len(pairs):
                    take[split_name] += 1
        else:
            take = dict(need)
        flips = [cell[0] in COMMUTATIVE and rng.random() < 0.5 for _ in pairs]  # one flip per problem: twins share it
        i = 0
        for split_name in active:
            mine, flip_flags = pairs[i : i + take[split_name]], flips[i : i + take[split_name]]
            i += take[split_name]
            n_word = min(n_words[split_name], len(mine))
            templates = HELD_T if split_specs[split_name]["templates"] == "held" else TRAIN_T
            for (operand_a, operand_b), is_flipped in zip(mine, flip_flags):
                splits[split_name].append(_item(split_name, cell, operand_a, operand_b, "bare", flipped=is_flipped))
            for (operand_a, operand_b), is_flipped in zip(mine[:n_word], flip_flags[:n_word]):
                splits[split_name].append(
                    _item(split_name, cell, operand_a, operand_b, "word", rng.choice(templates), flipped=is_flipped)
                )
        report.append(
            {
                "cell": cell_name(cell),
                "splits": active,
                "found": len(pairs),
                "wanted": sum(need.values()),
                "short": len(pairs) < sum(need.values()),
            }
        )
    return splits, report


# The approved sizes (user, 2026-11-03; plan 02, 'Sizing proposal'): items per cell, guard = floor + ceiling cells. 25%
# word problems except T1 (paired bare and word). T1b is the 'natural' scoring mode applied to T1's word items. T3 and
# T4 are not generated here.
PROPOSED_SPECS = {
    "dev": {"n": {"informative": 90, "guard": 20}},
    "heldout": {"n": {"informative": 45, "guard": 20}},
    "transfer_t1": {"n": {"informative": 20}, "paired": True, "templates": "held"},
    "transfer_t2": {"n": {"informative": 40, "guard": 10}, "cells": "t2"},
}


def main() -> None:
    """Command line: generate the dataset."""
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["pilot"])
    parser.add_argument("--per-cell", type=int, default=50)
    parser.add_argument(
        "--cells", choices=sorted(CELL_SETS), default="default", help="'t2' = the out-of-range transfer cells"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    splits, report = build_splits(args.seed, {"pilot": {"n": args.per_cell, "cells": args.cells}})
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "items.jsonl"), "w") as file:
        for item in splits["pilot"]:
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
    json.dump(
        {"seed": args.seed, "per_cell": args.per_cell, "cell_set": args.cells, "word_frac": WORD_FRAC, "cells": report},
        open(os.path.join(out_dir, "cells.json"), "w"),
        indent=1,
    )
    format_counts = Counter(i["format"] for i in splits["pilot"])
    short = [row["cell"] for row in report if row["short"]]
    print(
        f"{len(splits['pilot'])} items {dict(format_counts)} in {len(report)} cells; {len(short)} cells smaller than "
        "requested: "
        f"{short}"
    )
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
