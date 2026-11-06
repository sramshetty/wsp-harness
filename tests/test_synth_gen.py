"""Tests for wsp.synth.gen. Each test says what it pins."""

import random
import re

import pytest

from wsp.synth import gen as synth_gen


# ---- independent reference implementations (digit by digit, no digit-sum identities) ----


def sim_add_carries(operand_a, operand_b):
    rest_a, rest_b, carry, carry_count = operand_a, operand_b, 0, 0
    while rest_a or rest_b or carry:
        column_sum = rest_a % 10 + rest_b % 10 + carry
        carry = column_sum // 10
        carry_count += carry
        rest_a, rest_b = rest_a // 10, rest_b // 10
    return carry_count


def sim_sub_borrows(operand_a, operand_b):
    rest_a, rest_b, borrow, borrow_count = operand_a, operand_b, 0, 0
    while rest_a or rest_b:
        column_diff = rest_a % 10 - rest_b % 10 - borrow
        borrow = 1 if column_diff < 0 else 0
        borrow_count += borrow
        rest_a, rest_b = rest_a // 10, rest_b // 10
    return borrow_count


def sim_mul_carry_total(operand_a, operand_b):
    """Schoolbook: every row a*b_j digit by digit (summing the carry values), then column-wise accumulation of the rows
    (summing the carry values again)."""
    rows, total = [], 0
    for j, digit_b in enumerate(map(int, reversed(str(operand_b)))):
        digits, row_carry = [], 0
        for digit_a in map(int, reversed(str(operand_a))):
            column_total = digit_a * digit_b + row_carry
            digits.append(column_total % 10)
            row_carry = column_total // 10
            total += row_carry
        digits.append(row_carry)  # the final carry becomes the row's top digit (already counted above)
        rows.append([0] * j + digits)
    col, carry = 0, 0
    while col < max(len(row) for row in rows) or carry:
        column_total = carry + sum(row[col] for row in rows if col < len(row))
        carry = column_total // 10
        total += carry
        col += 1
    return total


# ---- carry definitions ----


def test_carry_identities_match_digit_by_digit_simulation():
    # Pins: carries() (digit-sum identities) agrees with an independent simulation for all three operations.
    rng = random.Random(1)
    for _ in range(3000):
        operand_a, operand_b = rng.randint(1, 10 ** rng.randint(1, 5) - 1), rng.randint(2, 10 ** rng.randint(1, 3) - 1)
        assert synth_gen.carries("add", operand_a, operand_b) == sim_add_carries(operand_a, operand_b)
        larger, smaller = max(operand_a, operand_b), min(operand_a, operand_b)
        assert synth_gen.carries("sub", larger, smaller) == sim_sub_borrows(larger, smaller)
        assert synth_gen.carries("mul", operand_a, operand_b) == sim_mul_carry_total(operand_a, operand_b)


@pytest.mark.parametrize(
    "operation,operand_a,operand_b,expected_carries",
    [
        ("add", 999, 1, 3),
        ("add", 123, 456, 0),
        ("add", 5, 5, 1),
        ("sub", 1000, 1, 3),
        ("sub", 123, 100, 0),
        ("sub", 52, 9, 1),
        ("mul", 5, 3, 1),
        ("mul", 11, 11, 0),
    ],
)
def test_carry_known_values(operation, operand_a, operand_b, expected_carries):
    # Pins: hand-checked examples (999+1 carries 3 times; 1000-1 borrows 3 times; 5*3=15 carries 1).
    assert synth_gen.carries(operation, operand_a, operand_b) == expected_carries


def test_mul_bins_cover_every_value_once():
    # Pins: no carry total falls in two bins or none.
    for carry_value in range(0, 80):
        assert sum(bin_low <= carry_value <= bin_high for bin_low, bin_high, _ in synth_gen.MUL_BINS) == 1


# ---- sampling ----

SPLITS, REPORT = synth_gen.build_splits(0, {"dev": 12, "heldout": 12, "transfer": 12})
ALL = [item for items in SPLITS.values() for item in items]


def test_answers_match_python_integers():
    # Pins: every stored answer is the true result, and the question text carries the operands.
    for item in ALL:
        operand_a, operand_b = item["a"], item["b"]
        assert item["answer"] == str(
            {"add": operand_a + operand_b, "sub": operand_a - operand_b, "mul": operand_a * operand_b}[item["op"]]
        )
        nums = sorted(int(number) for number in re.findall(r"\d+", item["question"]))
        # as a set: the multiplication templates mention b first
        assert nums == sorted([operand_a, operand_b]), item["question"]


def test_operands_have_the_cell_digit_counts_and_subtraction_is_positive():
    # Pins: exact digit counts (no leading zeros), a > b for subtraction, and no 0 or 1 as a one-digit operand.
    for item in ALL:
        assert len(str(item["a"])) == item["digits_a"] and len(str(item["b"])) == item["digits_b"]
        if item["op"] == "sub":
            assert item["a"] > item["b"]
        for operand, n_digits in ((item["a"], item["digits_a"]), (item["b"], item["digits_b"])):
            assert n_digits > 1 or operand >= 2


def test_every_item_sits_in_its_cell():
    # Pins: the carry count and bin stored on an item are the real ones, and the cell name is consistent.
    for item in ALL:
        carry_total = synth_gen.carries(item["op"], item["a"], item["b"])
        assert item["carries"] == carry_total and item["carry_bin"] == synth_gen.carry_bin(item["op"], carry_total)
        assert item["cell"] == f"{item['op']}|{item['digits_a']}x{item['digits_b']}|c{item['carry_bin']}"


def test_sampling_is_roughly_uniform_within_a_cell():
    # Pins: within a 2-digit add cell with 1 carry, the leading digit of `a` is not stuck on a few values.
    rng = random.Random(0)
    pairs = synth_gen.sample_cell(("add", (2, 2), "1"), 400, rng)
    lead = {operand_a // 10 for operand_a, _ in pairs}
    assert len(pairs) == 400 and len(lead) >= 8


def test_small_cells_return_what_exists_without_duplicates():
    # Pins: 1-digit subtraction with 0 borrows has exactly 28 problems (a > b, both 2-9); asking for 100 returns those.
    pairs = synth_gen.sample_cell(("sub", (1, 1), "0"), 100, random.Random(0))
    assert len(pairs) == 28 and len(set(pairs)) == 28


# ---- splits ----


def _keys(items):
    return {synth_gen.problem_key(i["op"], i["a"], i["b"]) for i in items}


def test_splits_are_disjoint_at_the_problem_level():
    # Pins: no problem (commutative pairs counted once) appears in two splits.
    split_keys = {split_name: _keys(items) for split_name, items in SPLITS.items()}
    names = list(split_keys)
    for i, split_a in enumerate(names):
        for split_b in names[i + 1 :]:
            assert not (split_keys[split_a] & split_keys[split_b]), (split_a, split_b)


def test_no_duplicate_bare_problems_within_a_split():
    # Pins: a bare problem appears once per split (a commutative twin like 3+5 and 5+3 does not).
    for split_name, items in SPLITS.items():
        bare = [synth_gen.problem_key(i["op"], i["a"], i["b"]) for i in items if i["format"] == "bare"]
        assert len(bare) == len(set(bare)), split_name


def test_word_problems_are_a_quarter_and_paired_with_a_bare_twin():
    # Pins: about 25% of each split is word problems, each sharing its operands with a bare item in the same split.
    for split_name, items in SPLITS.items():
        words = [i for i in items if i["format"] == "word"]
        bare = {(i["op"], i["a"], i["b"]) for i in items if i["format"] == "bare"}
        assert 0.18 <= len(words) / len(items) <= 0.27, (split_name, len(words) / len(items))
        assert all((word_item["op"], word_item["a"], word_item["b"]) in bare for word_item in words)


def test_transfer_uses_only_held_back_templates():
    # Pins: template split: dev/held-out use templates 0-3, transfer only 4-5, so transfer wording is unseen.
    for split_name, items in SPLITS.items():
        used = {i["template"] for i in items if i["format"] == "word"}
        assert used <= set(synth_gen.HELD_T if split_name == "transfer" else synth_gen.TRAIN_T), split_name


def test_display_order_is_randomised_for_commutative_ops_only_and_twins_agree():
    # Pins: add/mul show operands in either order, sub never; the question matches `flipped`; twins flip together.
    commutative_items = [i for i in ALL if i["op"] != "sub"]
    assert 0.35 < sum(i["flipped"] for i in commutative_items) / len(commutative_items) < 0.65
    assert not any(i["flipped"] for i in ALL if i["op"] == "sub")
    for i in ALL:
        if i["format"] == "bare":
            first, second = (i["b"], i["a"]) if i["flipped"] else (i["a"], i["b"])
            assert i["question"] == f"{first} {synth_gen.OPSYM[i['op']]} {second} ="
    flag = {(i["split"], i["op"], i["a"], i["b"]): i["flipped"] for i in ALL if i["format"] == "bare"}
    for i in ALL:
        if i["format"] == "word":
            assert flag[(i["split"], i["op"], i["a"], i["b"])] == i["flipped"]


def test_templates_fill_cleanly():
    # Pins: no leftover braces, and each template mentions both operands.
    for operation, templates in synth_gen.TEMPLATES.items():
        for template in templates:
            question = template.format(a=123, b=456)
            assert "{" not in question and "123" in question and "456" in question


def test_same_seed_reproduces_and_a_different_seed_differs():
    # Pins: determinism (needed for frozen splits to be regenerable) and that the seed matters.
    again, _ = synth_gen.build_splits(0, {"dev": 12, "heldout": 12, "transfer": 12})
    other, _ = synth_gen.build_splits(1, {"dev": 12, "heldout": 12, "transfer": 12})
    assert again == SPLITS and other != SPLITS


def test_no_cell_pair_describes_the_same_commutative_problems():
    # Pins: regression for the 1x2 / 2x1 multiplication bug: no two cells share an unordered operand shape.
    mul_shapes = [
        tuple(sorted(shape))
        for operation, shape, carry_bin in synth_gen.all_cells()
        if operation == "mul" and carry_bin == "0"
    ]
    assert len(mul_shapes) == len(set(mul_shapes)), mul_shapes


def test_multiples_of_ten_are_downweighted_but_present(monkeypatch):
    # Pins: x10, x20, ... are down-weighted but not removed; compare against unweighted sampling per cell.
    def share(carry_bin):
        pairs = synth_gen.sample_cell(("mul", (3, 2), carry_bin), 300, random.Random(0))
        return sum(operand_b % 10 == 0 for _, operand_b in pairs) / len(pairs)

    weighted = {carry_bin: share(carry_bin) for carry_bin in ("0", "1-3", "4-8")}
    monkeypatch.setattr(synth_gen, "TEN_KEEP", 1.0)
    unweighted = {carry_bin: share(carry_bin) for carry_bin in ("0", "1-3", "4-8")}
    for carry_bin in weighted:
        assert 0 < weighted[carry_bin] < 0.6 * unweighted[carry_bin], (
            carry_bin,
            weighted[carry_bin],
            unweighted[carry_bin],
        )


def test_report_flags_short_cells():
    # Pins: cells with fewer problems than requested are reported, not silently padded.
    assert any(report_row["short"] for report_row in REPORT)
    assert all(report_row["found"] <= report_row["wanted"] for report_row in REPORT if report_row["short"])


# ---- transfer splits T1 (unseen word templates) and T2 (out-of-range cells) ----

FULL, FULL_REPORT = synth_gen.build_splits(
    0,
    {
        "dev": 12,
        "heldout": 12,
        "transfer_t1": {"n": 6, "paired": True, "templates": "held"},
        "transfer_t2": {"n": 12, "cells": "t2"},
    },
)
IN_RANGE_SHAPES = {(op, sh) for op, sh, _ in synth_gen.all_cells()}


def test_t1_is_paired_and_uses_only_held_back_templates():
    # Pins the unseen-wording transfer set: each problem is a bare and a word item using only held-back templates.
    transfer_t1 = FULL["transfer_t1"]
    bare = {(i["op"], i["a"], i["b"]): i["flipped"] for i in transfer_t1 if i["format"] == "bare"}
    words = [i for i in transfer_t1 if i["format"] == "word"]
    assert len(words) == len(bare) > 0
    assert all(bare[(word_item["op"], word_item["a"], word_item["b"])] == word_item["flipped"] for word_item in words)
    assert {word_item["template"] for word_item in words} <= set(synth_gen.HELD_T)


def test_t2_cells_lie_outside_every_in_range_cell():
    # Pins: no out-of-range cell shares an operation and shape with an in-range cell.
    assert not ({(operation, shape) for operation, shape, _ in synth_gen.t2_cells()} & IN_RANGE_SHAPES)
    assert {i["cell"] for i in FULL["transfer_t2"]}.isdisjoint(
        {i["cell"] for split_name in ("dev", "heldout", "transfer_t1") for i in FULL[split_name]}
    )


def test_t2_items_have_the_out_of_range_shapes_and_the_usual_mix():
    # Pins the out-of-range set: only 6-digit add/sub and mul 3x3 / 5x2, consistent carries, about 25% word problems.
    transfer_t2 = FULL["transfer_t2"]
    assert {(i["op"], i["digits_a"], i["digits_b"]) for i in transfer_t2} <= {
        ("add", 6, 6),
        ("sub", 6, 6),
        ("mul", 3, 3),
        ("mul", 5, 2),
    }
    assert all(i["carries"] == synth_gen.carries(i["op"], i["a"], i["b"]) for i in transfer_t2)
    words = [i for i in transfer_t2 if i["format"] == "word"]
    assert 0.18 <= len(words) / len(transfer_t2) <= 0.27 and {word_item["template"] for word_item in words} <= set(
        synth_gen.TRAIN_T
    )


def test_all_four_splits_are_disjoint_at_the_problem_level():
    # Pins: dev, held-out, T1 and T2 share no problem (commutative pairs counted once).
    split_keys = {split_name: _keys(items) for split_name, items in FULL.items()}
    names = list(split_keys)
    for i, split_a in enumerate(names):
        for split_b in names[i + 1 :]:
            assert not (split_keys[split_a] & split_keys[split_b]), (split_a, split_b)


def test_dev_and_heldout_contain_no_out_of_range_items_and_word_mix_is_unchanged():
    # Pins: adding the transfer sets does not leak 6-digit problems into dev/held-out, and keeps 25% word problems.
    for split_name in ("dev", "heldout"):
        items = FULL[split_name]
        assert all((i["op"], (i["digits_a"], i["digits_b"])) in IN_RANGE_SHAPES for i in items)
        words = [i for i in items if i["format"] == "word"]
        assert 0.18 <= len(words) / len(items) <= 0.27 and {word_item["template"] for word_item in words} <= set(
            synth_gen.TRAIN_T
        )


def test_spec_forms_are_equivalent_and_unknown_cell_sets_fail():
    # Pins: the integer spec equals the dict form with defaults; an unknown cell set is an error.
    dev_a, _ = synth_gen.build_splits(0, {"dev": 12})
    dev_b, _ = synth_gen.build_splits(0, {"dev": {"n": 12}})
    assert dev_a == dev_b
    with pytest.raises(KeyError):
        synth_gen.build_splits(0, {"dev": {"n": 12, "cells": "nope"}})


# ---- cell classes and class-based sizes ----


def test_every_cell_has_a_class():
    # Pins: cell_classes.json covers every in-range and out-of-range cell.
    names = {synth_gen.cell_name(cell) for cell in synth_gen.all_cells() + synth_gen.t2_cells()}
    assert names <= set(synth_gen.cell_classes()), sorted(names - set(synth_gen.cell_classes()))[:5]
    assert set(synth_gen.cell_classes().values()) == {"informative", "floor", "ceiling"}


def test_class_based_n_gives_informative_cells_more_than_guard_cells():
    # Pins: class-based sizes give about n items per informative cell and the guard size per guard cell; 0 drops it.
    splits, report = synth_gen.build_splits(
        0, {"dev": {"n": {"informative": 20, "guard": 6}}, "heldout": {"n": {"informative": 10}}}
    )
    class_of_cell = synth_gen.cell_classes()
    items_per_cell = {}
    for item in splits["dev"]:
        items_per_cell.setdefault(item["cell"], []).append(item)
    assert all(
        len(cell_items) <= (20 if class_of_cell[cell] == "informative" else 6)
        for cell, cell_items in items_per_cell.items()
    )
    assert (
        max(len(cell_items) for cell, cell_items in items_per_cell.items() if class_of_cell[cell] == "informative")
        == 20
    )
    assert (
        max(len(cell_items) for cell, cell_items in items_per_cell.items() if class_of_cell[cell] != "informative") == 6
    )
    assert {i["cell"] for i in splits["heldout"]} <= {
        cell for cell in items_per_cell if class_of_cell[cell] == "informative"
    }  # held-out has no guard cells here


def test_a_cell_without_a_class_is_an_error_not_a_skip(monkeypatch):
    # Pins: stale classes fail loudly.
    monkeypatch.setattr(synth_gen, "_CLASSES", [{}])
    with pytest.raises(KeyError):
        synth_gen.build_splits(0, {"dev": {"n": {"informative": 5}}})


def test_no_cell_is_empty_by_construction():
    # Pins: every cell can supply a problem; tiny cells like mul|2x1|c16+ are legitimate and reported as short.
    for cell in synth_gen.all_cells() + synth_gen.t2_cells():
        assert synth_gen.sample_cell(cell, 1, random.Random(0)), synth_gen.cell_name(cell)
