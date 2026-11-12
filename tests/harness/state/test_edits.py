"""Tests for the weight reader, the edit store and the save_edit guard. Each test says what it pins."""

import json
import os

import numpy as np
import pytest

from wsp.harness.state.edits import BaseWeights, EditRefused, EditStore, EMPTY_STATE
from wsp.harness.kernel.runtime import stnp


@pytest.fixture
def store(model_dir, tmp_path):
    return EditStore(BaseWeights(os.path.join(model_dir, "model.safetensors")), str(tmp_path / "edits"))


DOWN = "model.layers.0.mlp.down_proj.weight"
OPROJ = "model.layers.0.self_attn.o_proj.weight"


def test_bf16_rounding_matches_torch():
    # Pins: our numpy bf16 rounding (nearest even) equals torch's cast, so hashes match the authors' checkpoints.
    import torch

    values = np.random.default_rng(1).normal(size=20000).astype(np.float32) * np.float32(10.0) ** np.random.default_rng(
        2
    ).integers(-6, 6, 20000)
    assert np.array_equal(stnp.bf16_round(values), torch.from_numpy(values).bfloat16().float().numpy())


def test_safetensors_roundtrip_and_shapes(model_dir):
    # Pins: the reader returns what the writer wrote (bf16-rounded) and reports shapes.
    base_weights = BaseWeights(os.path.join(model_dir, "model.safetensors"))
    assert base_weights.shape(DOWN) == (4, 6) and DOWN in base_weights.names()
    weights = base_weights.f32(DOWN)
    assert np.array_equal(weights, stnp.bf16_round(weights))


@pytest.mark.parametrize("name", ["model.norm.weight", "model.embed_tokens.weight", "lm_head.weight"])
def test_final_norm_and_embedding_are_refused(store, name):
    # Pins the authors' rule: no edits to the final norm or the embedding / output matrix.
    shape = store.base.shape(name) if name in store.base.names() else (4,)
    with pytest.raises(EditRefused, match="not allowed"):
        store.save_edit(name, np.ones(shape, np.float32))
    assert store.edited() == [] and store.state_hash() == EMPTY_STATE


def test_unknown_name_wrong_shape_and_nonfinite_are_refused(store):
    # Pins: only the model's own tensors, with unchanged shapes and finite values.
    with pytest.raises(EditRefused, match="unknown tensor"):
        store.save_edit("model.layers.9.fake.weight", np.ones((2, 2)))
    with pytest.raises(EditRefused, match="shape"):
        store.save_edit(DOWN, np.ones((3, 6)))
    bad_tensor = store.base.f32(DOWN).copy()
    bad_tensor[0, 0] = np.nan
    with pytest.raises(EditRefused, match="NaN"):
        store.save_edit(DOWN, bad_tensor)


@pytest.mark.parametrize("multiplier", [2.0, 0.5, -1.0, 1.37])
def test_whole_tensor_constant_multiple_is_refused(store, multiplier):
    # Pins the authors' rule: an edit that only multiplies a whole tensor by a constant (even -1) is refused.
    with pytest.raises(EditRefused, match="multiplied by a constant"):
        store.save_edit(DOWN, store.base.f32(DOWN) * np.float32(multiplier))


def test_row_column_and_single_entry_edits_are_allowed(store):
    # Pins: scaling a ROW or COLUMN (the authors' edits halve MLP columns), or changing one entry, is a legitimate edit.
    weights = store.base.f32(DOWN)
    row_edit = weights.copy()
    row_edit[1] *= 2
    column_edit = weights.copy()
    column_edit[:, 2] *= 0.5
    single_entry_edit = weights.copy()
    single_entry_edit[0, 0] += 1.0
    assert store.save_edit(DOWN, row_edit)["changed_entries"] == 6
    assert store.save_edit(DOWN, column_edit)["changed_entries"] == 4
    assert store.save_edit(DOWN, single_entry_edit)["changed_entries"] == 1


def test_identical_to_original_stores_nothing_and_clears_an_earlier_edit(store):
    # Pins: re-saving the original is not an edit; it also removes an earlier edit of that tensor.
    weights = store.base.f32(DOWN).copy()
    weights[0, 0] += 1
    store.save_edit(DOWN, weights)
    with pytest.raises(EditRefused, match="identical to the original"):
        store.save_edit(DOWN, store.base.f32(DOWN))
    assert store.edited() == [] and store.state_hash() == EMPTY_STATE


def test_edits_are_stored_in_bf16_and_load_returns_the_edit(store):
    # Pins: the stored tensor is bf16-rounded; load() returns the edit, then the base after a drop.
    weights = store.base.f32(DOWN).copy()
    weights[0, 0] = 0.123456789
    store.save_edit(DOWN, weights)
    assert store.load(DOWN)[0, 0] == stnp.bf16_round(np.float32([0.123456789]))[0]
    store.drop_edit(DOWN)
    assert np.array_equal(store.load(DOWN), store.base.f32(DOWN))


def test_state_hash_chain_is_order_independent_and_returns_to_empty(store, tmp_path):
    # Pins the hash chain: the state hash depends on the set of edits, not their order; every change is logged.
    down_weights, o_proj_weights = store.base.f32(DOWN).copy(), store.base.f32(OPROJ).copy()
    down_weights[0, 0] += 1
    o_proj_weights[1, 1] += 1
    store.save_edit(DOWN, down_weights)
    hash_one_edit = store.state_hash()
    store.save_edit(OPROJ, o_proj_weights)
    hash_two_edits = store.state_hash()
    assert hash_one_edit != hash_two_edits and hash_two_edits != EMPTY_STATE
    store.drop_edit(DOWN)
    store.drop_edit(OPROJ)
    assert store.state_hash() == EMPTY_STATE
    store.save_edit(OPROJ, o_proj_weights)
    store.save_edit(DOWN, down_weights)
    assert store.state_hash() == hash_two_edits
    chain = [json.loads(line) for line in open(os.path.join(store.dir, "chain.jsonl"))]
    assert [chain_record["seq"] for chain_record in chain] == list(range(1, 7)) and chain[1][
        "state_hash"
    ] == hash_two_edits


def test_kernel_visible_export_mirrors_the_edits(store):
    # Pins: the files the sandboxed kernel reads appear on save and vanish on drop.
    weights = store.base.f32(DOWN).copy()
    weights[0, 0] += 1
    store.save_edit(DOWN, weights)
    assert os.path.exists(os.path.join(store.dir, DOWN + ".npy"))
    store.drop_edit(DOWN)
    assert not os.path.exists(os.path.join(store.dir, DOWN + ".npy"))


def test_export_final_has_the_authors_hash_convention(store, tmp_path):
    # Pins: the manifest records SHA-256 of the bf16 bit patterns of base and edited tensors, as the authors' do.
    weights = store.base.f32(DOWN).copy()
    weights[2, 3] -= 0.5
    store.save_edit(DOWN, weights)
    manifest = store.export_final(str(tmp_path / "final"))
    tensor_entry = manifest["tensors"][0]
    assert tensor_entry["name"] == DOWN and tensor_entry["changed_entries"] == 1
    assert tensor_entry["base_sha256"] == stnp.sha256_bits(stnp.bf16_bits(store.base.f32(DOWN)))
    assert tensor_entry["edited_sha256"] == stnp.sha256_bits(np.load(str(tmp_path / "final" / "edit.npz"))["t0"])


# ---- added after the first mutation run (each pins a rule that no test protected)


def test_bf16_ties_round_to_even():
    # Pins round-half-to-even: exact ties go to the even bfloat16 neighbour, like torch (random data never hits one).
    import torch

    bits = np.array(
        [0x3F808000, 0x3F818000, 0x3F828000, 0x3F838000, 0xBF818000], dtype=np.uint32
    )  # low 16 bits == 0x8000: exact ties, alternating parity
    values = bits.view(np.float32)
    assert np.array_equal(stnp.bf16_round(values), torch.from_numpy(values).bfloat16().float().numpy())
    assert list(stnp.bf16_bits(values)) == [0x3F80, 0x3F82, 0x3F82, 0x3F84, 0xBF82]


def test_the_tensor_hash_is_a_known_answer_and_covers_every_element():
    # Pins the hash convention: SHA-256 of the uint16 bit pattern's bytes; changing only the last element changes it.
    import hashlib

    bits = np.array([1, 2, 3, 40000], dtype=np.uint16)
    assert stnp.sha256_bits(bits) == hashlib.sha256(np.array([1, 2, 3, 40000], dtype="<u2").tobytes()).hexdigest()
    changed = bits.copy()
    changed[-1] ^= 1
    assert stnp.sha256_bits(bits) != stnp.sha256_bits(changed)


def test_a_small_edit_is_not_mistaken_for_a_rescale(store):
    # Pins: a 1% change to one entry is a legitimate edit, not a rescale (only the 'scale about 1' guard says so).
    weights = store.base.f32(DOWN).copy()
    weights[1, 1] *= 1.01
    assert not np.array_equal(stnp.bf16_bits(weights), stnp.bf16_bits(store.base.f32(DOWN)))
    assert store.save_edit(DOWN, weights)["changed_entries"] == 1


def test_a_structured_edit_whose_scale_equals_one_group_is_still_allowed(tmp_path):
    # Pins: rows scaled by 1, 2 and 3 are not a whole-tensor rescale even though some entries equal c*original.
    model_copy_dir = tmp_path / "m"
    model_copy_dir.mkdir()
    stnp.save_bf16(
        str(model_copy_dir / "model.safetensors"), {"model.layers.0.mlp.down_proj.weight": np.ones((6, 4), np.float32)}
    )
    scaled_store = EditStore(BaseWeights(str(model_copy_dir / "model.safetensors")), str(tmp_path / "e"))
    weights = np.ones((6, 4), np.float32)
    weights[2:4] *= 2
    weights[4:] *= 3
    assert scaled_store.save_edit("model.layers.0.mlp.down_proj.weight", weights)["changed_entries"] == 16
    with pytest.raises(EditRefused, match="constant"):
        scaled_store.save_edit("model.layers.0.mlp.down_proj.weight", np.full((6, 4), 2.0, np.float32))


def test_the_state_hash_depends_on_the_tensor_contents(store):
    # Pins: two different edits of the same tensor give different state hashes (identical-request detection needs it).
    first_weights, second_weights = store.base.f32(DOWN).copy(), store.base.f32(DOWN).copy()
    first_weights[0, 0] += 1
    second_weights[0, 1] += 1
    store.save_edit(DOWN, first_weights)
    hash_a = store.state_hash()
    store.save_edit(DOWN, second_weights)
    assert store.state_hash() != hash_a


def test_dropping_an_edit_that_does_not_exist_is_refused(store):
    # Pins: a clean refusal (EditRefused), not a KeyError.
    with pytest.raises(EditRefused, match="has no edit"):
        store.drop_edit(DOWN)


def test_the_protected_tensors_come_from_the_store_not_from_fixed_names(model_dir, tmp_path):
    # Pins: a store built with its own protected map refuses exactly those names, with the reason given.
    base = BaseWeights(os.path.join(model_dir, "model.safetensors"))
    custom = EditStore(base, str(tmp_path / "custom"), protected={DOWN: "a test reason"})
    with pytest.raises(EditRefused, match="a test reason"):
        custom.save_edit(DOWN, base.f32(DOWN) + 1)
    custom.save_edit(OPROJ, base.f32(OPROJ) + 1)
    with pytest.raises(EditRefused, match="the final norm"):
        EditStore(base, str(tmp_path / "default")).save_edit("model.norm.weight", base.f32("model.norm.weight") + 1)
