"""Tests for wsp.synth.data (versioned, checksummed data). Each test says what it pins."""

import pytest

from wsp.synth import data as synth_data
from wsp.synth import gen as synth_gen

SPECS = {
    "dev": {"n": {"informative": 6, "guard": 2}},
    "heldout": {"n": {"informative": 4}},
    "transfer_t1": {"n": {"informative": 2}, "paired": True, "templates": "held"},
}


def test_freeze_writes_manifest_and_loads_identical_items(tmp_path):
    # Pins: a frozen version round-trips exactly and its manifest counts are right.
    manifest = synth_data.freeze("t", 0, root=str(tmp_path), specs=SPECS)
    built, _ = synth_gen.build_splits(0, SPECS)
    for name, items in built.items():
        assert synth_data.load("t", name, root=str(tmp_path)) == items
        assert manifest["files"][name]["items"] == len(items)
    assert set(manifest["code_sha256"]) == {"gen.py", "cell_classes.json", "score.py"} and manifest["seed"] == 0


def test_a_frozen_version_is_never_overwritten(tmp_path):
    # Pins: freezing an existing version is an error, not a silent replacement.
    synth_data.freeze("t", 0, root=str(tmp_path), specs=SPECS)
    with pytest.raises(FileExistsError):
        synth_data.freeze("t", 0, root=str(tmp_path), specs=SPECS)


def test_tampering_is_detected_on_load_and_verify(tmp_path):
    # Pins: changing a single byte of a frozen file makes load and verify fail.
    synth_data.freeze("t", 0, root=str(tmp_path), specs=SPECS)
    path = tmp_path / "t" / "dev.jsonl.gz"
    tampered_bytes = bytearray(path.read_bytes())
    tampered_bytes[-5] ^= 0xFF
    path.write_bytes(bytes(tampered_bytes))
    with pytest.raises(ValueError):
        synth_data.load("t", "dev", root=str(tmp_path))
    with pytest.raises(ValueError):
        synth_data.verify("t", root=str(tmp_path))


def test_same_code_and_seed_give_byte_identical_files_and_a_new_seed_does_not(tmp_path):
    # Pins reproducibility: the same specs and seed freeze to equal checksums; another seed differs.
    first = synth_data.freeze("a", 0, root=str(tmp_path), specs=SPECS)
    second = synth_data.freeze("b", 0, root=str(tmp_path), specs=SPECS)
    other_seed = synth_data.freeze("c", 1, root=str(tmp_path), specs=SPECS)
    assert {file_name: entry["sha256"] for file_name, entry in first["files"].items()} == {
        file_name: entry["sha256"] for file_name, entry in second["files"].items()
    }
    assert first["files"]["dev"]["sha256"] != other_seed["files"]["dev"]["sha256"]


def test_verify_passes_on_an_untouched_version(tmp_path):
    synth_data.freeze("t", 0, root=str(tmp_path), specs=SPECS)  # Pins: the happy path
    assert synth_data.verify("t", root=str(tmp_path))["version"] == "t"


def test_the_pinned_checksums_cover_exactly_the_frozen_split_files(tmp_path):
    # Pins: regenerating v1 gives the pinned SHA-256 for every split file, and the pins name no other file.
    synth_data.freeze("v1", 0, root=str(tmp_path))
    synth_data.check_frozen("v1", str(tmp_path))
    files = {entry["file"] for entry in synth_data.manifest("v1", str(tmp_path))["files"].values()}
    assert files == set(synth_data.FROZEN_SHA256["v1"])


def test_a_changed_split_file_or_an_unpinned_version_fails_the_pinned_check(tmp_path):
    # Pins: one altered byte, or a version without pins, is refused and never accepted silently.
    synth_data.freeze("v1", 0, root=str(tmp_path))
    with open(tmp_path / "v1" / "dev.jsonl.gz", "ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="dev.jsonl.gz"):
        synth_data.check_frozen("v1", str(tmp_path))
    with pytest.raises(ValueError, match="no checksums"):
        synth_data.check_frozen("v2", str(tmp_path))
