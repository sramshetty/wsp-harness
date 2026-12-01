"""Published runs: the sparse edit rebuild, its hash checks, the privacy scan and the folders under `runs/`. Each test
says what it pins."""

import glob
import gzip
import hashlib
import json
import os

import numpy as np
import pytest

from wsp import model as wsp_model
from wsp import shared_runs
from wsp.harness.kernel.runtime import stnp
from wsp.harness.state import specs
from wsp.harness.state.edits import BaseWeights, EditStore

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS = sorted(os.path.dirname(os.path.dirname(path)) for path in glob.glob(f"{ROOT}/runs/*/inputs/config.json"))
TENSOR = "model.layers.0.mlp.down_proj.weight"


def load_json(path):
    with open(path) as file:
        return json.load(file)


@pytest.fixture
def tiny_model(tmp_path):
    weights = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
    stnp.save_bf16(str(tmp_path / shared_runs.WEIGHTS_FILE), {TENSOR: weights})
    return str(tmp_path), weights


@pytest.fixture
def exported(tiny_model, tmp_path):
    """An edit saved and exported by the harness's own store: columns 1 and 3 times 0 and 2."""
    model_dir, weights = tiny_model
    store = EditStore(
        BaseWeights(os.path.join(model_dir, shared_runs.WEIGHTS_FILE)), str(tmp_path / "edits"), protected={}
    )
    edited = weights.copy()
    edited[:, 1] *= 0
    edited[:, 3] *= 2
    store.save_edit(TENSOR, edited)
    manifest = store.export_final(str(tmp_path / "final"))
    spec = [{"tensor": TENSOR, "columns": [1], "factor": 0}, {"tensor": TENSOR, "columns": [3], "factor": 2}]
    return model_dir, spec, manifest, edited


# Pins: a spec rebuilds exactly what the harness exports, including its state hash.
def test_a_spec_rebuilds_the_exported_edit(exported):
    model_dir, spec, manifest, edited = exported
    edit = shared_runs.rebuild_edit(spec, model_dir)
    assert np.array_equal(stnp.bits_to_f32(edit[TENSOR]), edited)
    assert shared_runs.edit_mismatches(edit, manifest, model_dir) == []


# Pins: a spec with one different factor is reported against the manifest.
def test_a_different_edit_is_reported(exported):
    model_dir, spec, manifest, _ = exported
    spec[1]["factor"] = 3
    problems = shared_runs.edit_mismatches(shared_runs.rebuild_edit(spec, model_dir), manifest, model_dir)
    assert f"{TENSOR}: the edited weights do not match" in problems
    assert "the state hash does not match" in problems


# Pins: factor lists become one piece per tensor, selector and factor, and rebuild the same edit.
def test_factor_lists_become_a_spec_of_the_same_edit(exported):
    model_dir, _, manifest, _ = exported
    spec = shared_runs.spec_from_factors({TENSOR: [[3, 2], [1, 0]]}, {})
    assert spec == [
        {"tensor": TENSOR, "columns": [1], "factor": 0.0},
        {"tensor": TENSOR, "columns": [3], "factor": 2.0},
    ]
    assert shared_runs.edit_mismatches(shared_runs.rebuild_edit(spec, model_dir), manifest, model_dir) == []


# Pins: single entries are grouped by factor and their positions sorted.
def test_entry_factors_become_entry_pieces():
    spec = shared_runs.spec_from_factors({}, {TENSOR: [[7, -0.5], [2, -0.5], [4, 0.5]]})
    assert spec == [
        {"tensor": TENSOR, "entries": [2, 7], "factor": -0.5},
        {"tensor": TENSOR, "entries": [4], "factor": 0.5},
    ]


# Pins: factor 0 leaves -0.0 at a negative weight, while "set_to" stores +0.0.
def test_set_to_zero_stores_positive_zero(tmp_path):
    stnp.save_bf16(str(tmp_path / shared_runs.WEIGHTS_FILE), {TENSOR: np.array([[-1.0, 2.0]], np.float32)})
    by_factor = shared_runs.rebuild_edit([{"tensor": TENSOR, "entries": [0, 1], "factor": 0}], str(tmp_path))
    by_value = shared_runs.rebuild_edit(shared_runs.zeroing_spec({TENSOR: [1, 0]}), str(tmp_path))
    assert by_factor[TENSOR].tolist() == [[0x8000, 0]] and by_value[TENSOR].tolist() == [[0, 0]]


@pytest.mark.parametrize(
    "piece",
    [
        {"tensor": TENSOR, "entries": [0], "set_to": 1},
        {"tensor": TENSOR, "columns": [0], "set_to": 0},
        {"tensor": TENSOR, "entries": [99], "set_to": 0},
    ],
)
# Pins: "set_to" takes only entries inside the tensor and only the value zero.
def test_a_malformed_set_to_piece_is_refused(tiny_model, piece):
    with pytest.raises(specs.SpecError):
        shared_runs.rebuild_edit([piece], tiny_model[0])


# Pins: an edit of other tensors than the manifest's is reported.
def test_other_tensors_are_reported(exported):
    model_dir, _, manifest, _ = exported
    assert "edited tensors differ" in shared_runs.edit_mismatches({}, manifest, model_dir)[0]


@pytest.mark.parametrize(
    "text",
    [
        "run in /home/someone/wsp_runs",
        "at /Users/someone/code",
        "under /mnt/c/Users/someone",
        "mail person.name@example.org",
        "key sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWx",
        "written by Someone.",
    ],
)
# Pins: machine paths, e-mail addresses, keys and the given words are found.
def test_private_text_is_found(text):
    assert shared_runs.private_matches(text, extra_words=["someone"])


# Pins: ordinary run text, including the sandbox's paths and a longer word containing a given one, is not private.
def test_sandbox_paths_are_not_private():
    text = "read /data/dev.jsonl, saved /work/spec.json from ~/wsp_data; someoneelse"
    assert shared_runs.private_matches(text, extra_words=["someone"]) == []


# Pins: the privacy scan looks inside compressed files.
def test_compressed_files_are_scanned(tmp_path):
    with gzip.open(tmp_path / "log.jsonl.gz", "wt") as file:
        file.write('{"path": "/home/someone/run"}\n')
    assert list(shared_runs.private_files(str(tmp_path))) == ["log.jsonl.gz"]


@pytest.fixture
def maps_folders(tmp_path):
    source, target = tmp_path / "new", tmp_path / "published"
    (source / "all").mkdir(parents=True)
    (source / "all" / "map.json").write_text("{}")
    return source, target


# Pins: publishing the same shared folder twice is allowed.
def test_a_shared_folder_is_published_once_and_accepted_again(maps_folders):
    source, target = maps_folders
    shared_runs.publish_folder(str(source), str(target))
    shared_runs.publish_folder(str(source), str(target))
    assert (target / "all" / "map.json").read_text() == "{}"


@pytest.mark.parametrize("change", ["other bytes", "a further file", "a missing file"])
# Pins: a published shared folder is never changed, since earlier runs pin its files.
def test_a_published_folder_is_never_changed(maps_folders, change):
    source, target = maps_folders
    shared_runs.publish_folder(str(source), str(target))
    before = shared_runs.folder_digests(str(target))
    if change == "other bytes":
        (source / "all" / "map.json").write_text("[]")
    elif change == "a further file":
        (source / "all" / "candidates.json").write_text("[]")
    else:
        (source / "all" / "map.json").unlink()
    with pytest.raises(ValueError, match="use a new folder name"):
        shared_runs.publish_folder(str(source), str(target))
    assert shared_runs.folder_digests(str(target)) == before


# Pins: at least one run is published, so the checks below cannot pass by finding nothing.
def test_there_is_a_published_run():
    assert RUNS


# Pins: no published file holds a key, a machine path or an e-mail address.
def test_published_runs_hold_nothing_private():
    for folder in ("runs", "data"):
        assert shared_runs.private_files(os.path.join(ROOT, folder)) == {}


@pytest.mark.parametrize("run", RUNS, ids=os.path.basename)
# Pins: a published prompt and community maps are the bytes the run recorded.
def test_published_inputs_match_their_hashes(run):
    config = load_json(os.path.join(run, "inputs", "config.json"))
    if "prompt_sha256" not in config:
        pytest.skip("a scripted edit has no prompt or maps")
    with open(os.path.join(run, "inputs", "prompt.txt"), "rb") as file:
        assert hashlib.sha256(file.read()).hexdigest() == config["prompt_sha256"]
    maps = config["settings"].get("community_maps")
    if maps:
        recorded = load_json(os.path.join(run, "inputs", "data_manifest.json"))["files"]
        map_files = {name: digest for name, digest in recorded.items() if name.startswith("communities/")}
        assert map_files
        for name, digest in map_files.items():
            assert shared_runs.file_sha256(os.path.join(ROOT, maps, name.removeprefix("communities/"))) == digest


@pytest.mark.parametrize("run", RUNS, ids=os.path.basename)
# Pins: a published spec rebuilds the run's final edit bit for bit (needs the downloaded base model).
def test_published_edits_rebuild(run):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    try:
        model_dir = huggingface_hub.snapshot_download(
            wsp_model.MODEL_ID, revision=wsp_model.REVISION, local_files_only=True
        )
    except Exception:
        pytest.skip("the base model is not downloaded")
    spec = load_json(os.path.join(run, "edit", "spec.json"))
    manifest = load_json(os.path.join(run, "edit", "manifest.json"))
    assert shared_runs.edit_mismatches(shared_runs.rebuild_edit(spec, model_dir), manifest, model_dir) == []
