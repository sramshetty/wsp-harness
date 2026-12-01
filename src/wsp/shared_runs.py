"""Runs published under `runs/`: rebuild a run's final edit from its sparse spec, check it against the recorded hashes,
and check that nothing private is in the published files."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
from collections.abc import Iterable

import numpy as np

from wsp.harness.audit.run_audit import SECRET
from wsp.harness.kernel.runtime import stnp
from wsp.harness.state import specs
from wsp.types import Json

WEIGHTS_FILE = "model.safetensors"
MACHINE_PATH = re.compile(r"/home/[A-Za-z_][\w.-]*|/Users/[A-Za-z_][\w.-]*|/mnt/[a-z]/[\w.-]+")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def file_sha256(path: str) -> str:
    """SHA-256 of a file's bytes."""
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def read_text(path: str) -> str:
    """A text file's contents; a `.gz` file is decompressed."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as file:
        return file.read()


def folder_digests(folder: str) -> dict[str, str]:
    """SHA-256 of every file under `folder`, by path relative to it."""
    return {
        os.path.relpath(os.path.join(root, name), folder): file_sha256(os.path.join(root, name))
        for root, _, names in os.walk(folder)
        for name in names
    }


def folder_conflicts(source: str, target: str) -> list[str]:
    """Files that differ, or exist on one side only, when `target` already exists (empty: `source` may be published).

    Published runs share input folders and pin their files by hash, so such a folder never changes.
    """
    if not os.path.exists(target):
        return []
    new, published = folder_digests(source), folder_digests(target)
    return sorted(name for name in set(new) | set(published) if new.get(name) != published.get(name))


def publish_folder(source: str, target: str) -> None:
    """Copy `source` to `target`; an existing `target` must already hold exactly the same files.

    Raises:
        ValueError: `target` exists with other contents.
    """
    conflicts = folder_conflicts(source, target)
    if conflicts:
        raise ValueError(f"{target} is published with other files; use a new folder name. Differences: {conflicts}")
    if not os.path.exists(target):
        shutil.copytree(source, target)


# ---------------------------------------------------------------------------
# The edit
# ---------------------------------------------------------------------------


def rebuild_edit(
    spec: list[Json],
    model_dir: str,
) -> dict[str, np.ndarray]:
    """The tensors a sparse spec makes from the unedited model.

    Args:
        spec: a list of pieces {"tensor", "rows" | "columns" | "entries", "factor"}, as `save_spec` takes it. A piece
            may instead be {"tensor", "entries", "set_to": 0}: "factor": 0 leaves -0.0 where a weight was negative, and
            this stores +0.0, for edits that were saved that way.
        model_dir: the unedited checkpoint's folder.

    Returns:
        tensor name -> bfloat16 bit patterns (uint16).
    """
    weights = os.path.join(model_dir, WEIGHTS_FILE)
    header, _ = stnp.read_header(weights)
    shapes = {name: tuple(entry["shape"]) for name, entry in header.items() if name != "__metadata__"}
    zeroed = [piece for piece in spec if "set_to" in piece]
    if any(set(piece) != {"tensor", "entries", "set_to"} or piece["set_to"] != 0 for piece in zeroed):
        raise specs.SpecError('a "set_to" piece is {"tensor", "entries", "set_to": 0}')
    # checked as factor pieces, so that their names and positions pass the same rules and cannot overlap other pieces
    as_factors = [
        {"tensor": piece["tensor"], "entries": piece["entries"], "factor": 0} if "set_to" in piece else piece
        for piece in spec
    ]
    positions = specs.flat_positions(as_factors, shapes)

    def load_original(name: str) -> np.ndarray:
        return stnp.load_f32(weights, name)

    tensors = specs.realize(positions, load_original, load_original)
    for piece in zeroed:
        tensors[piece["tensor"]].reshape(-1)[piece["entries"]] = 0.0
    return {name: stnp.bf16_bits(tensor) for name, tensor in tensors.items()}


def spec_from_factors(
    columns: dict[str, list[list[float]]],
    entries: dict[str, list[list[float]]],
) -> list[Json]:
    """A sparse spec from per-tensor factor lists.

    Args:
        columns: tensor name -> [[column, factor]].
        entries: tensor name -> [[flat position, factor]].

    Returns:
        One piece per tensor, selector and factor, in a fixed order.
    """
    spec: list[Json] = []
    for selector, changes in (("columns", columns), ("entries", entries)):
        for name in sorted(changes):
            by_factor: dict[float, list[int]] = {}
            for index, factor in changes[name]:
                by_factor.setdefault(float(factor), []).append(int(index))
            spec += [
                {"tensor": name, selector: sorted(indices), "factor": factor}
                for factor, indices in sorted(by_factor.items())
            ]
    return spec


def zeroing_spec(
    entries: dict[str, list[int]],
) -> list[Json]:
    """A spec that sets single entries to +0.0.

    Args:
        entries: tensor name -> flat positions.
    """
    return [{"tensor": name, "entries": sorted(entries[name]), "set_to": 0} for name in sorted(entries)]


def state_hash(edit: dict[str, np.ndarray]) -> str:
    """The edit store's hash of an edit state: one line per edited tensor, in name order."""
    lines = "".join(f"{name}:{stnp.sha256_bits(bits)}\n" for name, bits in sorted(edit.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def edit_mismatches(
    edit: dict[str, np.ndarray],
    manifest: Json,
    model_dir: str,
) -> list[str]:
    """How a rebuilt edit differs from the exported manifest of a run (empty: they are bit for bit the same).

    Args:
        edit: tensor name -> bits, from `rebuild_edit`.
        manifest: the run's `final/manifest.json`.
        model_dir: the unedited checkpoint's folder.
    """
    recorded = {entry["name"]: entry for entry in manifest["tensors"]}
    if set(edit) != set(recorded):
        return [f"edited tensors differ: rebuilt {sorted(edit)}, recorded {sorted(recorded)}"]
    problems = []
    weights = os.path.join(model_dir, WEIGHTS_FILE)
    for name, entry in recorded.items():
        base = stnp.bf16_bits(stnp.load_f32(weights, name))
        if stnp.sha256_bits(base) != entry["base_sha256"]:
            problems.append(f"{name}: the unedited weights are not the ones the run used")
        if stnp.sha256_bits(edit[name]) != entry["edited_sha256"]:
            problems.append(f"{name}: the edited weights do not match")
        if int((edit[name] != base).sum()) != entry["changed_entries"]:
            problems.append(f"{name}: the number of changed entries does not match")
    if state_hash(edit) != manifest["state_hash"]:
        problems.append("the state hash does not match")
    return problems


def write_final(
    edit: dict[str, np.ndarray],
    manifest: Json,
    run_dir: str,
) -> None:
    """Write `run_dir/final/` as the harness exports it, so the evaluator can load the edit.

    Args:
        edit: tensor name -> bits, matching `manifest`.
        manifest: the run's `final/manifest.json`.
        run_dir: folder to write into.
    """
    final_dir = os.path.join(run_dir, "final")
    os.makedirs(final_dir)
    arrays = {entry["key"]: edit[entry["name"]] for entry in manifest["tensors"]}
    np.savez(os.path.join(final_dir, "edit.npz"), **arrays)  # type: ignore[arg-type]  # numpy stub quirk
    with open(os.path.join(final_dir, "manifest.json"), "w") as file:
        json.dump(manifest, file, indent=1)


# ---------------------------------------------------------------------------
# Privacy
# ---------------------------------------------------------------------------


def private_matches(
    text: str,
    extra_words: Iterable[str] = (),
) -> list[str]:
    """Strings in `text` that must not be published: keys, machine paths, e-mail addresses and the given words.

    Args:
        text: contents of a file to publish.
        extra_words: further words to look for, whatever their case (such as the local user name).
    """
    found = []
    for kind, pattern in (("key", SECRET), ("path", MACHINE_PATH), ("email", EMAIL)):
        found += [f"{kind}: {match[:60]}" for match in sorted(set(pattern.findall(text)))]
    for word in extra_words:
        if re.search(rf"(?<![A-Za-z]){re.escape(word)}(?![A-Za-z])", text, re.IGNORECASE):
            found.append(f"word: {word}")
    return found


def private_files(
    folder: str,
    extra_words: Iterable[str] = (),
) -> dict[str, list[str]]:
    """`private_matches` for every file under `folder`; only files with matches are listed.

    Args:
        folder: the folder to publish.
        extra_words: further words to look for.
    """
    words = list(extra_words)
    result = {}
    for root, _, names in os.walk(folder):
        for name in sorted(names):
            path = os.path.join(root, name)
            matches = private_matches(read_text(path), words)
            if matches:
                result[os.path.relpath(path, folder)] = matches
    return result
