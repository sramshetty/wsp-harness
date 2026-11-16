"""The model profile: sizes, point resolution and protected tensors from a checkpoint's config."""

import json

import pytest

from wsp.harness.profile import GEMMA_POINTS, UnknownPoint, ModelProfile

GEMMA_CONFIG = {
    "model_type": "gemma3_text",
    "num_hidden_layers": 6,
    "hidden_size": 32,
    "intermediate_size": 64,
    "torch_dtype": "bfloat16",
    "tie_word_embeddings": True,
    "layer_types": ["sliding_attention"] * 2 + ["full_attention"] + ["sliding_attention"] * 2 + ["full_attention"],
}
LLAMA_CONFIG = {
    "model_type": "llama",
    "num_hidden_layers": 4,
    "hidden_size": 16,
    "intermediate_size": 48,
    "dtype": "float16",
    "tie_word_embeddings": False,
}


def test_a_gemma_config_gives_its_sizes_full_attention_layers_and_points():
    # Pins: sizes come from the config, full-attention layers from layer_types, and the Gemma table is used.
    profile = ModelProfile.from_config(GEMMA_CONFIG)
    assert (profile.n_layers, profile.d_model, profile.d_mlp, profile.weight_dtype) == (6, 32, 64, "bfloat16")
    assert profile.full_attention_layers == (2, 5) and dict(profile.points) == GEMMA_POINTS
    assert profile.protected["model.embed_tokens.weight"].endswith("(tied)")
    assert "(tied)" not in profile.protected["model.norm.weight"]


def test_a_llama_like_config_has_a_smaller_point_table_and_all_layers_attend_fully():
    # Pins: families without a layer_types list attend to the whole context everywhere; no post-norm aliases.
    profile = ModelProfile.from_config(LLAMA_CONFIG)
    assert profile.full_attention_layers == (0, 1, 2, 3) and profile.weight_dtype == "float16"
    assert "mlp_post" not in profile.points and profile.resolve("mlp_in", 1) == (
        "model.layers.1.post_attention_layernorm",
        "output",
    )
    assert "(tied)" not in profile.protected["model.embed_tokens.weight"]


def test_an_unknown_family_gets_no_aliases_but_raw_module_paths_still_resolve(caplog):
    # Pins: an unknown model type is accepted with a warning; a module path resolves with its side.
    with caplog.at_level("WARNING"):
        profile = ModelProfile.from_config({**LLAMA_CONFIG, "model_type": "something_new"})
    assert profile.aliases() == [] and "no point table" in caplog.text
    assert profile.resolve("model.layers.2.mlp.up_proj:input") == ("model.layers.2.mlp.up_proj", "input")
    assert profile.resolve("model.layers.2.mlp.up_proj") == ("model.layers.2.mlp.up_proj", "output")


def test_a_nested_text_config_is_read():
    # Pins: multimodal configs keep the language model's sizes under text_config.
    profile = ModelProfile.from_config({"model_type": "gemma3", "text_config": GEMMA_CONFIG})
    assert profile.n_layers == 6 and profile.family == "gemma3"


def test_an_alias_resolves_with_its_layer_and_refuses_a_missing_or_out_of_range_layer():
    # Pins: layer-indexed aliases need a layer inside the model; bad points are refused with the allowed list.
    profile = ModelProfile.from_config(GEMMA_CONFIG)
    assert profile.resolve("attn_in", 5) == ("model.layers.5.self_attn.o_proj", "input")
    assert profile.resolve("resid", 0) == ("model.layers.0", "output")
    for bad_layer in (None, 6, -1, True):
        with pytest.raises(UnknownPoint):
            profile.resolve("attn_in", bad_layer)
    with pytest.raises(UnknownPoint, match="attn_in"):
        profile.resolve("model.layers.1.mlp:sideways")


def test_the_caps_take_the_models_layer_count_and_full_attention_layers():
    # Pins: apply_caps overrides only the model-dependent entries.
    profile = ModelProfile.from_config(GEMMA_CONFIG)
    caps = profile.apply_caps({"texts": 1024, "n_layers": 18, "full_attention_layers": (5, 11, 17)})
    assert caps == {"texts": 1024, "n_layers": 6, "full_attention_layers": (2, 5)}


def test_a_checkpoint_folder_without_a_config_falls_back_to_gemma_3_270m(tmp_path):
    # Pins: the small test checkpoints have no config.json; a folder with one is read.
    assert ModelProfile.from_model_dir(str(tmp_path)).n_layers == 18
    (tmp_path / "config.json").write_text(json.dumps(LLAMA_CONFIG))
    assert ModelProfile.from_model_dir(str(tmp_path)).family == "llama"


def test_the_real_gemma_3_270m_config_matches_the_built_in_profile():
    # Pins: the built-in profile equals what the cached model's config gives (skipped without the model).
    from huggingface_hub import try_to_load_from_cache

    from wsp import model as wsp_model

    path = try_to_load_from_cache(wsp_model.MODEL_ID, "config.json", revision=wsp_model.REVISION)
    if not isinstance(path, str):
        pytest.skip("the Gemma 3 270M config is not cached")
    from_config = ModelProfile.from_config(json.load(open(path)))
    built_in = ModelProfile.gemma3_270m()
    assert (from_config.n_layers, from_config.d_model, from_config.d_mlp, from_config.full_attention_layers) == (
        built_in.n_layers,
        built_in.d_model,
        built_in.d_mlp,
        built_in.full_attention_layers,
    )
    assert dict(from_config.points) == dict(built_in.points)


def test_a_checkpoint_that_is_not_bfloat16_is_refused_when_a_run_is_built(tmp_path, model_dir):
    # Pins: the edit store rounds to bfloat16, so a float16 checkpoint stops the run before it starts.
    import json as json_module

    from fakes import FakeService

    from wsp.harness.setup import build_run

    (tmp_path / "data").mkdir()
    with open(f"{model_dir}/config.json", "w") as file:
        json_module.dump(LLAMA_CONFIG, file)  # float16 weights
    with pytest.raises(ValueError, match="float16"):
        build_run(
            str(tmp_path / "run"),
            model_dir,
            str(tmp_path / "data"),
            FakeService(),
            budget=1,
            dev_ids=["d1"],
            allow_unsafe_launcher=True,
        )
