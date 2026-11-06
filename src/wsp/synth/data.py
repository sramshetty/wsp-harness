"""Versioned, checksummed synthetic-arithmetic data.

A version is a directory results/synth/<version>/ written once and never edited: `freeze` refuses to overwrite and
`load` verifies every file's SHA-256 against manifest.json. Any change is a new version. The manifest records the seed,
specs, templates and the SHA-256 of the generating code (there is no git history to tie data to code). Files are gzip
with a zero timestamp, so refreezing gives byte-identical files.

    python -m wsp.synth.data freeze --version v1 [--seed 0]
    python -m wsp.synth.data verify --version v1

The agent must never read the held-out file; the sandbox exposes only dev."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time

from wsp.synth import gen as synth_gen

from typing import Any
from wsp.types import Item, Json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../results/synth"))


def sha256(path: str) -> str:
    """SHA-256 hex digest of the file at `path`."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_gz(path: str, items: list[Item]) -> None:
    raw_bytes = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items).encode()
    with open(path, "wb") as file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=file, mtime=0) as gzip_file:  # mtime 0: byte-reproducible
            gzip_file.write(raw_bytes)


def _code_hashes() -> dict[str, str]:
    here = os.path.dirname(os.path.abspath(__file__))
    return {
        file_name: sha256(os.path.join(here, file_name)) for file_name in ("gen.py", "cell_classes.json", "score.py")
    }


def freeze(
    version: str, seed: int = 0, root: str | None = None, specs: dict[str, Any] | None = None, notes: str = ""
) -> Json:
    """Build the splits and write them under root/version. Refuses to overwrite an existing version.

    Args:
        version: name of the new version.
        seed: generation seed.
        root: data directory (default ROOT).
        specs: per-split specs (default PROPOSED_SPECS).
        notes: free text stored in the manifest.
    """
    root = root or ROOT
    version_dir = os.path.join(root, version)
    if os.path.exists(version_dir):
        raise FileExistsError(f"{version_dir} exists: a frozen version is never edited; make a new version")
    specs = specs or synth_gen.PROPOSED_SPECS
    splits, report = synth_gen.build_splits(seed, specs)
    os.makedirs(version_dir)
    files = {}
    for name, items in splits.items():
        path = os.path.join(version_dir, f"{name}.jsonl.gz")
        _write_gz(path, items)
        files[name] = {
            "file": f"{name}.jsonl.gz",
            "sha256": sha256(path),
            "items": len(items),
            "bare": sum(i["format"] == "bare" for i in items),
            "word": sum(i["format"] == "word" for i in items),
        }
    manifest = {
        "version": version,
        "created": time.strftime("%Y-%m-%d"),
        "seed": seed,
        "specs": specs,
        "files": files,
        "code_sha256": _code_hashes(),
        "templates": synth_gen.TEMPLATES,
        "train_templates": synth_gen.TRAIN_T,
        "held_templates": synth_gen.HELD_T,
        "cell_classes_sha256_note": "cell_classes.json defines informative / floor / ceiling from the unedited model's "
        "pilot",
        "short_cells": [{k: row[k] for k in ("cell", "splits", "found", "wanted")} for row in report if row["short"]],
        "notes": notes,
    }
    json.dump(manifest, open(os.path.join(version_dir, "manifest.json"), "w"), indent=1)
    rows = ["| file | items | bare | word | sha256 |", "|---|---|---|---|---|"]
    rows += [
        f"| {entry['file']} | {entry['items']:,} | {entry['bare']:,} | {entry['word']:,} | `{entry['sha256']}` |"
        for entry in files.values()
    ]
    open(os.path.join(version_dir, "SPLITS.md"), "w").write(
        f"# Synthetic arithmetic data, version {version}\n\nFrozen {manifest['created']}, seed {seed}. **Never "
        "edited**: any change is a new version.\n"
        f"Built by `wsp.synth.data freeze` from `gen.PROPOSED_SPECS`; code hashes and specs are in `manifest.json`.\n\n"
        + "\n".join(rows)
        + "\n"
    )
    return manifest


def manifest(version: str, root: str | None = None) -> Json:
    """Hashes and sizes of every file of dataset `version` under `root`."""
    return json.load(open(os.path.join(root or ROOT, version, "manifest.json")))


def verify(version: str, root: str | None = None) -> Json:
    """Re-check every file's SHA-256; returns the manifest, raises ValueError on a mismatch."""
    manifest_data = manifest(version, root)
    for name, entry in manifest_data["files"].items():
        got = sha256(os.path.join(root or ROOT, version, entry["file"]))
        if got != entry["sha256"]:
            raise ValueError(
                f"{version}/{entry['file']}: checksum {got[:12]}... does not match the manifest "
                f"{entry['sha256'][:12]}..."
            )
    return manifest_data


def load(version: str, split: str, root: str | None = None, check: bool = True) -> list[Item]:
    """Items of one split of a data version, checksum-verified (check=False to skip).

    Args:
        version: data version.
        split: split name.
        root: data directory (default ROOT).
        check: verify the file's checksum.
    """
    root = root or ROOT
    manifest_data = manifest(version, root)
    entry = manifest_data["files"][split]
    path = os.path.join(root, version, entry["file"])
    if check and sha256(path) != entry["sha256"]:
        raise ValueError(f"{version}/{entry['file']} does not match its recorded checksum")
    with gzip.open(path, "rt") as file:
        return [json.loads(line) for line in file]


def main() -> None:
    """Command line: build or check the frozen dataset."""
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["freeze", "verify"])
    parser.add_argument("--version", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    if args.cmd == "freeze":
        manifest_data = freeze(args.version, args.seed, notes=args.notes)
        print(f"froze {args.version}:", {k: v["items"] for k, v in manifest_data["files"].items()})
    else:
        manifest_data = verify(args.version)
        print(f"{args.version}: all {len(manifest_data['files'])} checksums match")


if __name__ == "__main__":
    main()
