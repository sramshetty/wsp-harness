"""Sparse edit specs: the one format in which `screen` measures candidate edits and `save_spec` saves them.

A spec is a list of pieces `{"tensor": name, "rows" | "columns" | "entries": [ints], "factor": number}`. A piece sets
the selected entries to `original * factor` (absolute, so applying a spec twice gives the same tensors); entries no
piece names keep their current value. `entries` are flat row-major positions; `rows` and `columns` need a 2-D tensor.
The parent realizes specs from its own tensors; the kernel only sends them."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np

from typing import Any

SELECTORS = ("rows", "columns", "entries")
MAX_SPEC_ENTRIES = 4_000_000


class SpecError(ValueError):
    """A malformed spec; the message is what the agent sees."""


def _indices(values: Any, size: int, where: str) -> np.ndarray:
    """A list of distinct plain ints in [0, size) as an int64 array."""
    if not isinstance(values, list) or not values:
        raise SpecError(f"{where} must be a non-empty list of integers")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < size:
            raise SpecError(f"{where} must hold integers in [0, {size}); got {value!r}")
    indices = np.asarray(values, dtype=np.int64)
    if len(np.unique(indices)) != len(indices):
        raise SpecError(f"{where} names an index twice")
    return indices


def is_finite_number(value: Any) -> bool:
    """A JSON number that is finite as a float (a bool is not a number; a huge integer is not finite)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def flat_positions(
    spec: Any,
    shapes: Mapping[str, tuple[int, ...]],
) -> dict[str, list[tuple[np.ndarray, float]]]:
    """Check a spec and turn it into flat positions per tensor.

    Args:
        spec: the spec, as the agent wrote it.
        shapes: tensor name -> shape of the model's tensors.

    Returns:
        tensor name -> [(flat positions, factor)] in piece order.

    Raises:
        SpecError: the spec is malformed, names an unknown tensor, an index out of range, the same entry twice, a
            non-finite factor, or more than MAX_SPEC_ENTRIES entries.
    """
    if not isinstance(spec, list) or not spec:
        raise SpecError("a spec must be a non-empty list of pieces")
    positions: dict[str, list[tuple[np.ndarray, float]]] = {}
    total = 0
    for number, piece in enumerate(spec):
        where = f"piece {number}"
        if not isinstance(piece, dict):
            raise SpecError(f"{where} must be an object")
        selectors = [key for key in SELECTORS if key in piece]
        if (
            set(piece) - {"tensor", "factor", *SELECTORS}
            or not {"tensor", "factor"} <= set(piece)
            or len(selectors) != 1
        ):
            raise SpecError(f'{where} needs "tensor", "factor" and exactly one of {list(SELECTORS)}, nothing else')
        name, factor, selector = piece.get("tensor"), piece["factor"], selectors[0]
        if not isinstance(name, str) or name not in shapes:
            raise SpecError(f"{where}: unknown tensor {name!r}")
        if not is_finite_number(factor):
            raise SpecError(f"{where}: factor must be a finite number")
        shape = shapes[name]
        if selector == "entries":
            flat = _indices(piece[selector], int(np.prod(shape)), f"{where} entries")
        elif len(shape) != 2:
            raise SpecError(f"{where}: {selector} need a 2-D tensor; {name} is {list(shape)}")
        elif selector == "rows":
            rows = _indices(piece[selector], shape[0], f"{where} rows")
            flat = (rows[:, None] * shape[1] + np.arange(shape[1])).ravel()
        else:
            columns = _indices(piece[selector], shape[1], f"{where} columns")
            flat = (np.arange(shape[0])[:, None] * shape[1] + columns).ravel()
        total += len(flat)
        if total > MAX_SPEC_ENTRIES:
            raise SpecError(f"the spec sets more than {MAX_SPEC_ENTRIES:,} entries")
        positions.setdefault(name, []).append((flat, float(factor)))
    for name, pieces in positions.items():
        flat = np.concatenate([piece_positions for piece_positions, _ in pieces])
        if len(np.unique(flat)) != len(flat):
            raise SpecError(f"two pieces set the same entry of {name}; give each entry once")
    return positions


def realize(
    positions: Mapping[str, list[tuple[np.ndarray, float]]],
    load_current: Callable[[str], np.ndarray],
    load_original: Callable[[str], np.ndarray],
) -> dict[str, np.ndarray]:
    """The tensors a spec makes: each touched tensor as it is now, with the selected entries set to original x factor.

    Args:
        positions: the spec's checked positions, from `flat_positions`.
        load_current: name -> the tensor as it is now (with any edit), float32.
        load_original: name -> the unedited tensor, float32.

    Returns:
        tensor name -> float32 array (not yet rounded to bfloat16).
    """
    tensors = {}
    for name, pieces in positions.items():
        tensor = np.array(load_current(name), dtype=np.float32)
        original = np.asarray(load_original(name), dtype=np.float32).reshape(-1)
        flat = tensor.reshape(-1)
        for piece_positions, factor in pieces:
            flat[piece_positions] = original[piece_positions] * np.float32(factor)
        tensors[name] = tensor
    return tensors
