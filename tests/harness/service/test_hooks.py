"""Hooks: request validation, position resolution, point parsing and the description (no GPU)."""

import pytest

from wsp.harness.profile import ModelProfile
from wsp.harness.service import hooks as hook_module
from wsp.harness.service.requests import CAPS, BadRequest, validate_request

CAPS_WITH_HOOKS = {**CAPS, "allow_hooks": True}
TEXTS = ["1 + 2 = 3"]


def request(**extra):
    return {"type": "teacher_forced", "model": "original", "texts": TEXTS, **extra}


def hook(**fields):
    return {"point": "L3.attn_in", "action": "capture", **fields}


def test_hooks_are_refused_unless_the_run_enables_them():
    # Pins: without caps["allow_hooks"] the two fields are unknown and refused, naming the unknown fields.
    with pytest.raises(BadRequest, match="unknown field"):
        validate_request(request(hooks=[hook()], positions=[-1]), set())
    validated = validate_request(request(hooks=[hook()], positions=[-1]), set(), CAPS_WITH_HOOKS)
    assert validated["hooks"] == [{"point": "L3.attn_in", "action": "capture"}] and validated["positions"] == [-1]


def test_a_request_without_hooks_is_unchanged_when_hooks_are_enabled():
    # Pins: enabling hooks adds nothing to ordinary requests.
    assert "hooks" not in validate_request(request(), set(), CAPS_WITH_HOOKS)


@pytest.mark.parametrize(
    "fields",
    [
        {"hooks": [], "positions": [-1]},
        {"hooks": [hook()] * 17, "positions": [-1]},
        {"hooks": [hook()]},
        {"hooks": "capture", "positions": [-1]},
        {"hooks": [hook(action="explode")], "positions": [-1]},
        {"hooks": [hook(point="")], "positions": [-1]},
        {"hooks": [hook(point=7)], "positions": [-1]},
        {"hooks": [hook(extra=1)], "positions": [-1]},
        {"hooks": [hook(factor=2)], "positions": [-1]},
        {"hooks": [hook(action="add")], "positions": [-1]},
        {"hooks": [hook(action="add", values="/etc/passwd")], "positions": [-1]},
        {"hooks": [hook(action="replace", values="/work/x.txt")], "positions": [-1]},
        {"hooks": [hook(action="add", values="/work/x.npy", factor=2)], "positions": [-1]},
        {"hooks": [hook(action="scale")], "positions": [-1]},
        {"hooks": [hook(action="scale", factor=float("nan"))], "positions": [-1]},
        {"hooks": [hook(action="scale", factor=True)], "positions": [-1]},
        {"hooks": [hook(action="scale", factor=1e9)], "positions": [-1]},
        {"hooks": [hook(action="ablate", dims=[3, 3])], "positions": [-1]},
        {"hooks": [hook(action="ablate", dims=[-1, 3])], "positions": [-1]},
        {"hooks": [hook(action="ablate", dims=[0])], "positions": [-1]},
        {"hooks": [hook()], "positions": []},
        {"hooks": [hook()], "positions": list(range(65))},
        {"hooks": [hook()], "positions": [True]},
        {"hooks": [hook()], "positions": "some"},
        {"hooks": [hook()], "positions": {"count": 2}},
        {"hooks": [hook()], "positions": {"from_end_of": "= ", "count": 0}},
        {"hooks": [hook()], "positions": {"from_end_of": "= ", "count": 65}},
        {"hooks": [hook()], "positions": {"from_end_of": "", "count": 2}},
        {"hooks": [hook()], "positions": {"from_end_of": "= ", "count": 2, "occurrence": "middle"}},
        {"hooks": [hook()], "positions": {"from_end_of": "= ", "count": 2, "extra": 1}},
    ],
)
def test_malformed_hooks_and_positions_are_refused_free(fields):
    # Pins: every field of a hook and of the position selector is checked.
    with pytest.raises(BadRequest):
        validate_request(request(**fields), set(), CAPS_WITH_HOOKS)


def test_every_action_normalizes_to_only_its_own_fields():
    # Pins: each action keeps exactly the fields it takes; defaults are filled in for the position selector.
    hooks = [
        hook(),
        hook(action="add", values="/work/v.npy"),
        hook(action="replace", values="/work/v.npy"),
        hook(action="scale", factor=0.5, dims=[0, 4]),
        hook(action="ablate"),
    ]
    validated = validate_request(
        request(hooks=hooks, positions={"from_end_of": "= ", "count": 2}), set(), CAPS_WITH_HOOKS
    )
    assert [h["action"] for h in validated["hooks"]] == ["capture", "add", "replace", "scale", "ablate"]
    assert validated["hooks"][3] == {"point": "L3.attn_in", "action": "scale", "factor": 0.5, "dims": [0, 4]}
    assert validated["positions"] == {"from_end_of": "= ", "count": 2, "occurrence": "last"}
    assert validate_request(request(hooks=[hook()], positions="all"), set(), CAPS_WITH_HOOKS)["positions"] == "all"


# one token per character, preceded by two empty-span special tokens, as the real tokenizer reports a text with <bos>
OFFSETS = [(0, 0), (0, 0)] + [(i, i + 1) for i in range(len(TEXTS[0]))]


def test_positions_from_a_list_wrap_negative_indices_and_refuse_those_outside_the_text():
    # Pins: negative positions count from the end; one outside the text is refused with the text's number.
    assert hook_module.resolve_positions([-1, 0, 2], TEXTS[0], OFFSETS, 0) == [len(OFFSETS) - 1, 0, 2]
    for bad in ([len(OFFSETS)], [-len(OFFSETS) - 1]):
        with pytest.raises(BadRequest, match="text 4"):
            hook_module.resolve_positions(bad, TEXTS[0], OFFSETS, 4)


def test_from_end_of_starts_at_the_token_that_ends_the_text_and_takes_count_tokens():
    # Pins: "= " ends at character 7 (two special tokens before it put that token at index 9); the count is clipped.
    selector = {"from_end_of": "= ", "count": 5, "occurrence": "last"}
    assert hook_module.resolve_positions(selector, TEXTS[0], OFFSETS, 0) == [9, 10]
    selector = {"from_end_of": "+", "count": 2, "occurrence": "last"}
    assert hook_module.resolve_positions(selector, TEXTS[0], OFFSETS, 0) == [4, 5]


def test_from_end_of_uses_the_last_or_the_first_occurrence_and_refuses_a_missing_text():
    # Pins: occurrence picks which match; a text that does not contain the substring is refused with its number.
    text = "1 = 2 = 3"
    offsets = [(0, 0)] + [(i, i + 1) for i in range(len(text))]
    last = hook_module.resolve_positions({"from_end_of": "= ", "count": 1, "occurrence": "last"}, text, offsets, 0)
    first = hook_module.resolve_positions({"from_end_of": "= ", "count": 1, "occurrence": "first"}, text, offsets, 0)
    assert (first, last) == ([4], [8])
    with pytest.raises(BadRequest, match="text 2 does not contain"):
        hook_module.resolve_positions({"from_end_of": "?", "count": 1, "occurrence": "last"}, text, offsets, 2)


def test_all_selects_every_token():
    # Pins: "all" is every token position including the special ones.
    assert hook_module.resolve_positions("all", TEXTS[0], OFFSETS, 0) == list(range(len(OFFSETS)))


def test_points_resolve_through_the_profile_or_as_raw_module_paths_and_bad_ones_are_refused():
    # Pins: L<layer>.<alias>, a raw path and its side; unknown aliases and layers become BadRequest.
    profile = ModelProfile.gemma3_270m()
    assert hook_module.parse_point("L12.attn_in", profile) == ("model.layers.12.self_attn.o_proj", "input")
    assert hook_module.parse_point("model.layers.2.mlp.up_proj:input", profile) == (
        "model.layers.2.mlp.up_proj",
        "input",
    )
    assert hook_module.parse_point("model.norm", profile) == ("model.norm", "output")
    for bad in ("L99.attn_in", "L3.no_such_alias", "model.norm:sideways", ":input"):
        with pytest.raises(BadRequest):
            hook_module.parse_point(bad, profile)


def test_the_description_lists_this_models_points():
    # Pins: the text names every alias of the profile, the position selectors and every action.
    text = hook_module.describe(ModelProfile.gemma3_270m())
    for phrase in ("attn_in", "mlp_post", "from_end_of", "capture", "replace", "scale", "ablate", "rows.npy"):
        assert phrase in text
    assert "mlp_post" not in hook_module.describe(
        ModelProfile.from_config(
            {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 8, "intermediate_size": 8}
        )
    )


# ---- hooks on generation requests

GENERATE = {"type": "generate", "model": "original", "problems": ["d1"], "n": 1}


def test_a_generation_request_takes_hooks_only_when_enabled_and_defaults_to_the_generated_positions():
    # Pins: hooks on generate are an unknown field without the option; with it, positions default to "generated".
    hooks = [{"point": "L3.attn_post", "action": "ablate"}]
    with pytest.raises(BadRequest, match="unknown field"):
        validate_request({**GENERATE, "hooks": hooks}, {"d1"})
    validated = validate_request({**GENERATE, "hooks": hooks}, {"d1"}, CAPS_WITH_HOOKS)
    assert validated["hooks"] == hooks and validated["positions"] == "generated"
    assert (
        validate_request({**GENERATE, "hooks": hooks, "positions": "all"}, {"d1"}, CAPS_WITH_HOOKS)["positions"]
        == "all"
    )
    assert "hooks" not in validate_request(GENERATE, {"d1"}, CAPS_WITH_HOOKS)


@pytest.mark.parametrize(
    "fields,pattern",
    [
        ({"hooks": [{"point": "L3.attn_in", "action": "capture"}]}, "capture is not available"),
        ({"hooks": [{"point": "L3.attn_in", "action": "ablate"}], "positions": [-1]}, '"generated"'),
        (
            {"hooks": [{"point": "L3.attn_in", "action": "ablate"}], "positions": {"from_end_of": "= ", "count": 2}},
            "all",
        ),
        ({"hooks": []}, "1 to 16"),
        ({"positions": "all"}, "1 to 16"),
        ({"hooks": [{"point": "L3.attn_in", "action": "add"}]}, "values"),
    ],
)
def test_generation_hooks_that_cannot_work_are_refused_free(fields, pattern):
    # Pins: no capture, no per-text positions, and the same per-hook rules as on teacher-forced requests.
    with pytest.raises(BadRequest, match=pattern):
        validate_request({**GENERATE, **fields}, {"d1"}, CAPS_WITH_HOOKS)
