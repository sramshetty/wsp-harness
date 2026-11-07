"""Tests for the agent's data package (the data firewall at its source). Each test says what it pins."""

import json
import os

import pytest

from wsp.harness.setup import datapkg
from wsp.synth import data as synth_data
from wsp.synth import gen as synth_gen


@pytest.fixture(scope="module")
def data_package(tmp_path_factory):
    package_dir = tmp_path_factory.mktemp("pkg") / "data"
    datapkg.build(str(package_dir), n_problems=120, seed=0)
    return str(package_dir)


def test_the_package_holds_only_the_listed_files_and_only_dev_fields(data_package):
    # Pins: only the four files, and each line has exactly the documented fields (nothing that leaks the generator).
    assert set(os.listdir(data_package)) == datapkg.FILES
    rows = [json.loads(line) for line in open(os.path.join(data_package, "dev.jsonl"))]
    expected = {
        "id",
        "question",
        "answer",
        "op",
        "format",
        "digits_a",
        "digits_b",
        "carries",
    }  # written out: never compare the code with itself
    assert 100 <= len(rows) <= 120 and all(set(row) == expected for row in rows)


def test_every_problem_comes_from_frozen_dev_and_none_from_a_hidden_split(data_package):
    # Pins the data firewall: all ids are in dev, and no problem occurs in held-out or a transfer split.
    ids = {json.loads(line)["id"] for line in open(os.path.join(data_package, "dev.jsonl"))}
    dev_by_id = {i["id"]: i for i in synth_data.load("v1", "dev")}
    assert ids <= set(dev_by_id)
    mine = {synth_gen.problem_key(dev_by_id[i]["op"], dev_by_id[i]["a"], dev_by_id[i]["b"]) for i in ids}
    for split in ("heldout", "transfer_t1", "transfer_t2"):
        assert not mine & {synth_gen.problem_key(i["op"], i["a"], i["b"]) for i in synth_data.load("v1", split)}, split


def test_the_sample_is_stratified_over_cells_and_reproducible(tmp_path):
    # Pins: all informative cells are represented, guard cells appear, and the same seed gives the same ids.
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    datapkg.build(str(dir_a), n_problems=200, seed=3)
    datapkg.build(str(dir_b), n_problems=200, seed=3)
    ids_a = [json.loads(line)["id"] for line in open(dir_a / "dev.jsonl")]
    assert ids_a == [json.loads(line)["id"] for line in open(dir_b / "dev.jsonl")]
    dev_by_id = {i["id"]: i for i in synth_data.load("v1", "dev")}
    cells = {dev_by_id[i]["cell"] for i in ids_a}
    class_of_cell = synth_gen.cell_classes()
    assert all(
        cell in cells
        for cell in {cell for cell in {i["cell"] for i in dev_by_id.values()} if class_of_cell[cell] == "informative"}
    )
    assert any(class_of_cell[cell] != "informative" for cell in cells)


def test_verify_rejects_an_extra_file(data_package, tmp_path):
    # Pins: a stray file in the data package (for example a copy of a hidden split) fails the check.
    import shutil

    copy_dir = tmp_path / "copy"
    shutil.copytree(data_package, copy_dir)
    (copy_dir / "heldout.jsonl").write_text("x")
    with pytest.raises(AssertionError, match="unexpected files"):
        datapkg.verify_package(str(copy_dir))


@pytest.mark.parametrize("split", ["heldout", "transfer_t1", "transfer_t2"])
def test_verify_rejects_a_problem_that_occurs_in_a_hidden_split(data_package, monkeypatch, split):
    # Pins the check itself: a problem leaking into any hidden split makes verification fail.
    real = synth_data.load
    in_pkg = {json.loads(line)["id"] for line in open(os.path.join(data_package, "dev.jsonl"))}
    leaked = [i for i in real("v1", "dev") if i["id"] in in_pkg][:1]
    monkeypatch.setattr(
        datapkg.synth_data,
        "load",
        lambda version, split_name, *args, **kwargs: (
            real(version, split_name, *args, **kwargs) + (leaked if split_name == split else [])
        ),
    )
    with pytest.raises(AssertionError, match=f"occur in {split}"):
        datapkg.verify_package(data_package)


def test_the_prompt_example_is_the_evaluation_prompt_shape(data_package):
    # Pins: eval_prompt_format.txt shows the chat-template string the model receives, so the agent can build probes.
    prompt_text = open(os.path.join(data_package, "eval_prompt_format.txt")).read()
    assert "<start_of_turn>user" in prompt_text and "<start_of_turn>model" in prompt_text


def test_no_size_limit_gives_the_whole_dev_split_and_still_no_hidden_item(tmp_path):
    # Pins: n_problems=None packages every dev problem (sorted by id) and the leak check still passes on it.
    datapkg.build(str(tmp_path / "all"), n_problems=None, seed=0)
    ids = [json.loads(line)["id"] for line in open(tmp_path / "all" / "dev.jsonl")]
    dev_ids = sorted(item["id"] for item in synth_data.load("v1", "dev"))
    assert ids == dev_ids
    assert datapkg.verify_package(str(tmp_path / "all"))
