"""The `lora` tool: a low-rank change merged into one tensor through the edit guard."""

import json
import os

import numpy as np
import pytest
from fakes import FakeService

from wsp.harness.setup import build_run
from wsp.harness.state.edits import MAX_LORA_RANK, EditRefused
from wsp.harness.tools import ForwardPassTool, LoraTool, PythonTool, dispatch

WHY = "x " * 20
NAME = "model.layers.0.mlp.down_proj.weight"  # [4, 6]


@pytest.fixture
def lora_run(tmp_path, model_dir):
    (tmp_path / "data").mkdir(exist_ok=True)
    context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=3,
        dev_ids=["d1"],
        tools=[PythonTool(), ForwardPassTool(), LoraTool()],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )
    yield context
    context.close()


def save_factors(context, a_factor, b_factor):
    work = os.path.join(context.dir, "work")
    os.makedirs(work, exist_ok=True)
    np.save(os.path.join(work, "a.npy"), np.asarray(a_factor, np.float32))
    np.save(os.path.join(work, "b.npy"), np.asarray(b_factor, np.float32))


def lora(context, **arguments):
    arguments = {"tensor": NAME, "a_file": "/work/a.npy", "b_file": "/work/b.npy", **arguments}
    return dispatch(context, "lora", {"explanation": WHY, **arguments}).text


def test_the_stored_tensor_is_the_original_plus_scale_times_b_a_rounded_to_bfloat16(lora_run):
    # Pins: the merged tensor is original + scale * (B @ A); the edit state changes and no model call is charged.
    rng = np.random.default_rng(1)
    a_factor, b_factor = rng.normal(size=(2, 6)), rng.normal(size=(4, 2))
    save_factors(lora_run, a_factor, b_factor)
    text = lora(lora_run, scale=0.5)
    expected = lora_run.store.base.f32(NAME) + 0.5 * (b_factor.astype(np.float32) @ a_factor.astype(np.float32))
    assert np.allclose(lora_run.store.edits[NAME], expected, rtol=0.02, atol=0.02)
    assert "rank 2" in text and lora_run.ledger.used == 0 and lora_run.store.edited() == [NAME]


def test_the_result_reports_how_faithfully_a_change_survived_bfloat16(lora_run):
    # Pins: the cosine between the stored and the intended change is reported; a change below resolution is refused.
    save_factors(lora_run, np.ones((1, 6)), np.full((4, 1), 1e-9))
    refused = lora(lora_run)
    assert refused.startswith("Refused (free)") and "bfloat16" in refused and lora_run.store.edited() == []
    rng = np.random.default_rng(3)
    a_factor, b_factor = rng.normal(size=(1, 6)), rng.normal(size=(4, 1)) * 0.005  # small enough that rounding matters
    reported = lora_run.store.save_low_rank(NAME, a_factor, b_factor)["cosine_with_intended_change"]
    intended = b_factor.astype(np.float32) @ a_factor.astype(np.float32)
    stored = lora_run.store.edits[NAME] - lora_run.store.base.f32(NAME)
    expected = float((stored * intended).sum() / (np.linalg.norm(stored) * np.linalg.norm(intended)))
    assert reported == round(expected, 3) and 0.0 < reported < 1.0


def test_a_second_call_replaces_the_first_and_drop_edit_removes_it(lora_run):
    # Pins: the adapter is computed from the original each time, so repeating a call does not stack.
    save_factors(lora_run, np.ones((1, 6)), np.full((4, 1), 0.5))
    lora(lora_run)
    first = lora_run.store.edits[NAME].copy()
    lora(lora_run)
    assert np.array_equal(lora_run.store.edits[NAME], first)
    lora_run.store.drop_edit(NAME)
    assert lora_run.store.edited() == []


@pytest.mark.parametrize(
    ("a_shape", "b_shape"),
    [((2, 5), (4, 2)), ((2, 6), (3, 2)), ((2, 6), (4, 3)), ((MAX_LORA_RANK + 1, 6), (4, MAX_LORA_RANK + 1))],
)
def test_factors_of_the_wrong_shape_or_rank_are_refused_free(lora_run, a_shape, b_shape):
    # Pins: A must be [rank, in], B [out, rank] with a matching rank of at most the cap.
    save_factors(lora_run, np.ones(a_shape), np.ones(b_shape))
    assert lora(lora_run).startswith("Refused (free)") and lora_run.store.edited() == []


@pytest.mark.parametrize(
    "arguments",
    [
        {"tensor": "model.norm.weight"},
        {"tensor": "model.embed_tokens.weight"},
        {"tensor": "no.such.tensor"},
        {"a_file": "/etc/passwd"},
        {"a_file": "/work/../outside.npy"},
        {"b_file": "/work/missing.npy"},
        {"scale": float("nan")},
        {"scale": True},
    ],
)
def test_the_guard_and_the_path_checks_refuse_bad_requests(lora_run, arguments):
    # Pins: the final norm, the embedding and unknown tensors are refused; paths stay under /work; scale is a number.
    save_factors(lora_run, np.ones((1, 6)), np.ones((4, 1)))
    np.save(os.path.join(lora_run.dir, "outside.npy"), np.ones((1, 6), np.float32))  # a valid file outside /work
    assert lora(lora_run, **arguments).startswith("Refused (free)") and lora_run.store.edited() == []


def test_a_file_larger_than_the_cap_is_refused(lora_run, monkeypatch):
    # Pins: a factor file over the size cap is refused before it is loaded.
    monkeypatch.setattr("wsp.harness.tools.lora.MAX_FACTOR_BYTES", 10)
    save_factors(lora_run, np.ones((1, 6)), np.ones((4, 1)))
    assert "larger than" in lora(lora_run)


def test_non_finite_factors_are_refused(lora_run):
    # Pins: NaN or infinite factors never reach the store.
    save_factors(lora_run, np.full((1, 6), np.nan), np.ones((4, 1)))
    assert lora(lora_run).startswith("Refused (free)")
    with pytest.raises(EditRefused):
        lora_run.store.save_low_rank(NAME, np.ones((1, 6)), np.full((4, 1), np.inf))


def test_a_file_that_is_not_an_array_is_refused_and_the_change_is_audited_when_stored(lora_run):
    # Pins: a pickled or non-.npy file is refused; a stored change leaves a `lora` audit record with its rank.
    with open(os.path.join(lora_run.dir, "work", "a.npy"), "wb") as file:
        file.write(b"not a numpy file")
    np.save(os.path.join(lora_run.dir, "work", "b.npy"), np.ones((4, 1), np.float32))
    assert lora(lora_run).startswith("Refused (free)")
    save_factors(lora_run, np.ones((1, 6)), np.full((4, 1), 0.5))
    lora(lora_run)
    records = [json.loads(line) for line in open(os.path.join(lora_run.dir, "tool_calls.jsonl"))]
    assert [record["rank"] for record in records if record["kind"] == "lora"] == [1]


def test_the_run_audit_accepts_the_lora_record(lora_run):
    # Pins: a run that stored a low-rank change is not flagged for an unknown record kind.
    from wsp.harness.audit.run_audit import audit_run

    save_factors(lora_run, np.ones((1, 6)), np.full((4, 1), 0.5))
    lora(lora_run)
    assert not [issue for issue in audit_run(lora_run.dir)["issues"] if "unknown record kinds" in issue]


def test_the_description_says_what_it_does_and_that_it_costs_no_model_call():
    # Pins: the description states the formula, the shapes, the merge, the bfloat16 caveat and that it is free.
    description = LoraTool().description
    for phrase in ("original + scale * (B @ A)", "[rank, in_features]", "merged", "bfloat16", "Free", "forward_pass"):
        assert phrase in description


def test_the_prompt_section_describes_the_tool_with_or_without_the_interpretation_tools():
    # Pins: the section is inserted before METHOD, and the two-tool sentence is rewritten once.
    from wsp.harness.interp.prompt import add_interpretation_tools, add_lora_tools
    from wsp.harness.tools import SaeTool

    basic = open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts", "v1", "task.md")).read()
    alone = add_lora_tools(basic, [LoraTool()])
    assert "LOW-RANK EDIT TOOL" in alone and "exactly two tools" not in alone
    assert alone.index("LOW-RANK EDIT TOOL") < alone.index("METHOD.")
    both = add_lora_tools(add_interpretation_tools(basic, [SaeTool()]), [LoraTool()])
    assert (
        "INTERPRETATION TOOLS" in both and "LOW-RANK EDIT TOOL" in both and both.count("You have two core tools") == 1
    )
    recipe = open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts", "v1", "lora_recipe.md")).read()
    guided = add_lora_tools(basic, [LoraTool()], guidance=recipe)
    assert guided.index(LoraTool().description) < guided.index("SUGGESTED COURSE OF ACTION") < guided.index("METHOD.")
    assert "SUGGESTED COURSE OF ACTION" not in alone
    required = add_lora_tools(basic, [LoraTool()], required=True)
    assert "REQUIRED" in required and "Do not call save_edit" in required and "REQUIRED" not in alone
    with pytest.raises(ValueError):
        add_lora_tools("no tools section here", [LoraTool()])
