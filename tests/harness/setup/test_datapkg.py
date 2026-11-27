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
        "prompt",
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


def test_the_prompt_example_is_the_evaluation_prompt_with_the_prefilled_equation(data_package):
    # Pins: the example is the first item's whole prompt, prefilled equation included; the two-<bos> rule is stated.
    prompt_text = open(os.path.join(data_package, "eval_prompt_format.txt")).read()
    first = json.loads(open(os.path.join(data_package, "dev.jsonl")).readline())
    assert repr(first["prompt"]) in prompt_text and "two <bos> tokens" in prompt_text
    assert first["prompt"].startswith("<bos><start_of_turn>user\n" + first["question"] + "<end_of_turn>")


def test_every_prompt_ends_with_the_equation_in_the_displayed_order_and_a_space(data_package):
    # Pins: `prompt` ends with "x op y = " rebuilt here from the operands, for word problems too.
    dev_by_id = {i["id"]: i for i in synth_data.load("v1", "dev")}
    rows = [json.loads(line) for line in open(os.path.join(data_package, "dev.jsonl"))]
    symbols = {"add": "+", "sub": "-", "mul": "×"}
    assert {row["format"] for row in rows} == {"bare", "word"}
    for row in rows:
        item = dev_by_id[row["id"]]
        first, second = (item["b"], item["a"]) if item.get("flipped") else (item["a"], item["b"])
        equation = f"{first} {symbols[row['op']]} {second} = "
        assert row["prompt"].endswith("<start_of_turn>model\n" + equation), row["id"]
        if row["format"] == "bare":
            assert row["question"] + " " == equation


def test_the_written_out_template_equals_the_tokenizers_chat_template(data_package):
    # Pins: the prompts built without a tokenizer are the ones the evaluation renders with the real chat template.
    from wsp import model as wsp_model
    from wsp.synth import score as synth_score

    try:
        tokenizer = wsp_model.load_tokenizer()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"Gemma tokenizer not available: {error}")
    dev_by_id = {i["id"]: i for i in synth_data.load("v1", "dev")}
    for line in open(os.path.join(data_package, "dev.jsonl")):
        row = json.loads(line)
        assert row["prompt"] == synth_score.render(tokenizer, dev_by_id[row["id"]], "prefill")


def test_no_size_limit_gives_the_whole_dev_split_and_still_no_hidden_item(tmp_path):
    # Pins: n_problems=None packages every dev problem (sorted by id) and the leak check still passes on it.
    datapkg.build(str(tmp_path / "all"), n_problems=None, seed=0)
    ids = [json.loads(line)["id"] for line in open(tmp_path / "all" / "dev.jsonl")]
    dev_ids = sorted(item["id"] for item in synth_data.load("v1", "dev"))
    assert ids == dev_ids
    assert datapkg.verify_package(str(tmp_path / "all"))


def write_map(maps_dir, name, ids):
    os.makedirs(maps_dir / name)
    json.dump({"ids": {"discovery": ids, "test": []}, "communities": []}, open(maps_dir / name / "map.json", "w"))
    json.dump([], open(maps_dir / name / "candidates.json", "w"))


def test_maps_are_added_with_their_hashes_and_a_map_naming_ids_outside_the_package_is_refused(tmp_path):
    # Pins: maps land in communities/<map>/ with hashes; any id outside the package (a hidden one too) is refused.
    package = tmp_path / "data"
    datapkg.build(str(package), n_problems=60, seed=0)
    inside = [json.loads(line)["id"] for line in open(package / "dev.jsonl")][:3]
    write_map(tmp_path / "maps", "good", inside)
    manifest = datapkg.add_maps(str(package), str(tmp_path / "maps"))
    assert (
        "communities/good/map.json" in manifest["files"] and "communities/<map>" in open(package / "README.txt").read()
    )
    for name, ids in (("hidden", [synth_data.load("v1", "heldout")[0]["id"]]), ("absent", ["dev:not-in-package"])):
        other = tmp_path / f"package_{name}"
        datapkg.build(str(other), n_problems=60, seed=0)
        write_map(tmp_path / f"maps_{name}", name, inside + ids)
        with pytest.raises(AssertionError, match="outside the agent's data package"):
            datapkg.add_maps(str(other), str(tmp_path / f"maps_{name}"))
        assert not os.path.exists(other / "communities" / name)
