"""The interpretation tools (`sae`, `transcoder`) on synthetic artifacts and the fake service."""

import json
import os

import numpy as np
import pytest
import torch
from fakes import FakeService, make_scope_artifacts

from wsp.harness.audit.run_audit import audit_run
from wsp.harness.interp.artifacts import ArtifactError, ScopeArtifacts
from wsp.harness.setup import build_run
from wsp.harness.tools import ForwardPassTool, PythonTool, SaeTool, TranscoderTool, dispatch

WHY = "I will read the active features at this position and compare them with what I expect from the failing prompts."
TEXTS = ["47 + 86 = 133", "12 + 9 = 21"]


@pytest.fixture
def artifacts(tmp_path):
    return ScopeArtifacts(make_scope_artifacts(str(tmp_path / "scope")))


@pytest.fixture
def scope_run(tmp_path, model_dir, artifacts):
    (tmp_path / "data").mkdir(exist_ok=True)
    service = FakeService()
    context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        service,
        budget=3,
        dev_ids=["d1"],
        tools=[PythonTool(), ForwardPassTool(), SaeTool(), TranscoderTool()],
        allow_unsafe_launcher=True,
        artifacts=artifacts,
        timeout=30,
        mem_mb=4000,
    )
    context.fake_service = service
    yield context
    context.close()


def call(context, tool, **arguments):
    return dispatch(context, tool, {"explanation": WHY, **arguments}).text


# ---- the descriptions
@pytest.mark.parametrize("tool", [SaeTool(), TranscoderTool()])
def test_each_description_says_what_it_reads_what_it_is_for_and_what_it_costs(tool):
    # Pins: the description states the purpose, the free versus charged actions and that it never edits weights.
    from wsp.harness.tools.scope import ACTIONS

    text = tool.description
    assert "Mechanistic use" in text and "cost one model call each" in text and "are free" in text
    assert "never changes weights" in text and "approximates" in text
    assert all(f"`{action}`" in text for action in ACTIONS)  # every action is described


# ---- free lookups
def test_list_and_feature_info_are_free(scope_run):
    # Pins: lookups cost no model call, list names the reference quality and feature_info writes the vectors to /work.
    listing = call(scope_run, "sae", action="list")
    assert "layer 1" in listing and "explained variance 0.90" in listing and scope_run.ledger.used == 0
    info = call(scope_run, "transcoder", action="feature_info", layer=2, feature_ids=[0, 5])
    assert info.count("raises") >= 2 and scope_run.ledger.used == 0
    folder = os.path.join(scope_run.dir, "work", "scope_info_1")
    assert np.load(os.path.join(folder, "decoder.npy")).shape == (2, 16)
    assert np.load(os.path.join(folder, "encoder.npy")).shape == (2, 16)
    assert not scope_run.fake_service.captures  # no model run


@pytest.mark.parametrize(
    "arguments",
    [
        {"action": "feature_info", "layer": 7, "feature_ids": [0]},
        {"action": "feature_info", "layer": 1, "feature_ids": []},
        {"action": "feature_info", "layer": 1, "feature_ids": [32]},
        {"action": "feature_info", "layer": 1, "feature_ids": list(range(17))},
        {"action": "nonsense"},
    ],
)
def test_bad_lookup_arguments_are_refused_free(scope_run, arguments):
    # Pins: an unknown layer, out-of-range or too many features and an unknown action are refused without cost.
    text = call(scope_run, "sae", **arguments)
    assert text.startswith("Refused (free)") and scope_run.ledger.used == 0
    if arguments.get("layer") == 7:
        assert "layer must be one of [1, 2]" in text  # the tool's own check, not the loader's


# ---- charged calls
def test_features_is_one_model_call_and_reports_error_and_files(scope_run):
    # Pins: features runs the model once, charges one unit, lists top features with tokens and writes the id/act files.
    text = call(scope_run, "sae", action="features", texts=TEXTS, layer=1, positions=[-1], top_k=4)
    assert scope_run.ledger.used == 1 and len(scope_run.fake_service.captures) == 1
    assert "relative reconstruction error" in text and "raises" in text and "scope_1" in text
    folder = os.path.join(scope_run.dir, "work", "scope_1")
    ids = np.load(os.path.join(folder, "feature_ids.npy"))
    assert ids.shape == (2, 4) and ids.max() < 32
    assert scope_run.fake_service.captures[0][2:] == ((1,), ("resid",))  # an SAE reads one site


def test_transcoder_features_reads_the_mlp_input_and_compares_with_the_mlp_output(scope_run):
    # Pins: the transcoder tool captures the MLP input and output sites, not the residual stream.
    call(scope_run, "transcoder", action="features", texts=TEXTS[:1], layer=2)
    assert scope_run.fake_service.captures[0][3] == ("mlp_in", "mlp_out")


def test_an_identical_charged_request_is_refused_free_and_a_different_one_is_charged(scope_run):
    # Pins: the shared charging rules apply to the interpretation tools: identical repeat free, new request one unit.
    call(scope_run, "sae", action="features", texts=TEXTS, layer=1)
    assert call(scope_run, "sae", action="features", texts=TEXTS, layer=1).startswith("Refused (free)")
    assert scope_run.ledger.used == 1
    call(scope_run, "sae", action="features", texts=TEXTS, layer=2)
    assert scope_run.ledger.used == 2


def test_a_failed_model_run_is_not_charged(scope_run):
    # Pins: if the model run fails the agent is told it was not counted and the ledger is unchanged.
    scope_run.fake_service.fail_capture = True
    text = call(scope_run, "sae", action="features", texts=TEXTS, layer=1)
    assert "NOT counted" in text and scope_run.ledger.used == 0
    scope_run.fake_service.fail_capture = False
    assert not call(scope_run, "sae", action="features", texts=TEXTS, layer=1).startswith("Refused")
    assert scope_run.ledger.used == 1


def test_fidelity_compares_every_layer_with_the_reference_and_costs_one_call(scope_run):
    # Pins: fidelity covers all layers in one model call and shows the reference next to each measurement.
    text = call(scope_run, "sae", action="fidelity", texts=TEXTS)
    assert scope_run.ledger.used == 1 and "layer 1:" in text and "layer 2:" in text and "(reference 0.900)" in text
    saved = json.load(open(os.path.join(scope_run.dir, "work", "scope_1", "fidelity.json")))
    assert set(saved) == {"1", "2"} and saved["1"]["tokens"] == sum(len(t) for t in TEXTS)


def test_the_model_argument_selects_the_edited_weights(scope_run):
    # Pins: model="edited" reads the edited copy (the service sees "edited"), "original" the original.
    call(scope_run, "sae", action="features", texts=TEXTS, layer=1, model="edited")
    assert scope_run.fake_service.captures[0][0] == "edited"


@pytest.mark.parametrize(
    "arguments",
    [
        {"texts": [], "layer": 1},
        {"texts": ["x"] * 17, "layer": 1},
        {"texts": TEXTS, "layer": 9},
        {"texts": TEXTS, "layer": 1, "positions": []},
        {"texts": TEXTS, "layer": 1, "positions": [0, 1, 2, 3, 4]},
        {"texts": TEXTS, "layer": 1, "top_k": 0},
        {"texts": TEXTS, "layer": 1, "top_k": 99},
        {"texts": TEXTS, "layer": 1, "positions": [500]},
    ],
)
def test_bad_charged_arguments_are_refused_free(scope_run, arguments):
    # Pins: texts, layer, positions and top_k are checked before any model run; nothing is charged.
    text = call(scope_run, "sae", action="features", **arguments)
    assert text.startswith(("Refused (free)", "The request failed and was NOT counted"))
    assert scope_run.ledger.used == 0


def test_texts_can_come_from_a_work_file(scope_run):
    # Pins: texts_file reads a JSON list under /work, like the forward-pass tool.
    json.dump(TEXTS, open(os.path.join(scope_run.dir, "work", "t.json"), "w"))
    call(scope_run, "sae", action="features", texts_file="/work/t.json", layer=1)
    assert scope_run.ledger.used == 1 and scope_run.fake_service.captures[0][1] == tuple(TEXTS)


def test_the_last_charged_call_closes_the_session_and_says_so(scope_run):
    # Pins: spending the whole budget on interpretation calls closes the session, like forward passes do.
    for layer in (1, 2):
        call(scope_run, "sae", action="features", texts=TEXTS, layer=layer)
    last = call(scope_run, "transcoder", action="fidelity", texts=TEXTS[:1])
    assert "This was your last model call" in last
    assert scope_run.closed_reason == "budget_spent"
    assert call(scope_run, "sae", action="list").startswith("Refused (not run, not counted): the session is closed")


# ---- the files and the run record
def test_the_audit_counts_interpretation_calls_with_the_ledger(scope_run):
    # Pins: charged interpretation calls are in the ledger, the audit records and the result files, so the audit agrees.
    call(
        scope_run,
        "forward_pass",
        request={"type": "teacher_forced", "model": "original", "texts": ["a"], "return": {"token_logprobs": True}},
    )
    call(scope_run, "sae", action="features", texts=TEXTS, layer=1)
    call(scope_run, "transcoder", action="fidelity", texts=TEXTS)
    scope_run.finish()
    report = audit_run(scope_run.dir)
    assert report["ok"], report["issues"]
    assert report["info"]["passes"] == 3
    records = [json.loads(line) for line in open(os.path.join(scope_run.dir, "tool_calls.jsonl"))]
    assert any(record["kind"] == "artifacts" and record["files"] for record in records)


# ---- the artifacts
def test_the_loader_applies_the_jumprelu_and_skip_formulas(artifacts):
    # Pins: encode = pre * (pre > threshold); an SAE rebuilds with w_dec and b_dec; a transcoder adds x @ skip.
    sae, transcoder = artifacts.load("sae", 1), artifacts.load("transcoder", 1)
    x = torch.randn(5, 16)
    pre = x @ sae.w_enc + sae.b_enc
    expected = pre * (pre > sae.threshold)
    assert torch.equal(sae.encode(x), expected)
    assert torch.allclose(sae.reconstruct(x), expected @ sae.w_dec + sae.b_dec)
    assert torch.allclose(
        transcoder.reconstruct(x), transcoder.decode(transcoder.encode(x)) + x @ transcoder.skip, atol=1e-6
    )


def test_a_changed_file_is_refused_at_load(tmp_path):
    # Pins: the manifest's SHA-256 is checked when the folder is opened; a flipped byte is refused.
    root = make_scope_artifacts(str(tmp_path / "scope"))
    path = os.path.join(root, "sae_layer_1", "params.safetensors")
    data = bytearray(open(path, "rb").read())
    data[-1] ^= 1
    open(path, "wb").write(bytes(data))
    with pytest.raises(ArtifactError, match="does not match"):
        ScopeArtifacts(root)
    ScopeArtifacts(root, verify=False)  # the check is the only thing that stops it


def test_a_missing_file_or_manifest_is_refused(tmp_path):
    # Pins: a missing manifest or file set fails at setup with a message saying what to run.
    with pytest.raises(ArtifactError, match="fetch_scope"):
        ScopeArtifacts(str(tmp_path / "empty"))
    root = make_scope_artifacts(str(tmp_path / "scope"))
    os.remove(os.path.join(root, "transcoder_layer_2", "config.json"))
    with pytest.raises(ArtifactError, match="missing"):
        ScopeArtifacts(root)


def test_a_tool_that_needs_artifacts_cannot_start_without_them(tmp_path, model_dir):
    # Pins: registering an interpretation tool with no artifacts fails when the run is built, not mid-run.
    (tmp_path / "data").mkdir()
    with pytest.raises(ValueError, match="read the interpretation artifacts"):
        build_run(
            str(tmp_path / "run"),
            model_dir,
            str(tmp_path / "data"),
            FakeService(),
            budget=2,
            dev_ids=["d1"],
            tools=[PythonTool(), SaeTool()],
            allow_unsafe_launcher=True,
        )


def test_the_basic_tools_offer_no_interpretation_tool():
    # Pins: the basic condition is a list without the interpretation tools.
    from wsp.harness.tools import default_tools

    assert [tool.name for tool in default_tools()] == ["python", "forward_pass"]


# ---- the prompt for the interpretability condition
def test_the_interpretation_prompt_adds_the_tool_descriptions_and_the_basic_prompt_does_not():
    # Pins: the extra section comes from the tools' own descriptions; the two-tool wording is replaced only when added.
    from wsp.harness.interp.prompt import add_interpretation_tools

    basic = open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts", "v1", "task.md")).read()
    assert "You have exactly two tools." in basic and "INTERPRETATION TOOLS" not in basic
    tools = [SaeTool(), TranscoderTool()]
    extended = add_interpretation_tools(basic, tools)
    assert "exactly two tools" not in extended and "INTERPRETATION TOOLS" in extended
    assert all(tool.description in extended for tool in tools)
    assert extended.index("INTERPRETATION TOOLS") < extended.index("METHOD.")
    with pytest.raises(ValueError):
        add_interpretation_tools("no tools section here", tools)


def test_the_guidance_is_added_after_the_tool_descriptions_only_when_given():
    # Pins: the optional course of action follows the tool descriptions, before METHOD, and is absent by default.
    from wsp.harness.interp.prompt import add_interpretation_tools

    prompts_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts", "v1")
    basic = open(os.path.join(prompts_dir, "task.md")).read()
    recipe = open(os.path.join(prompts_dir, "interp_recipe.md")).read()
    tools = [SaeTool(), TranscoderTool()]
    with_recipe = add_interpretation_tools(basic, tools, recipe)
    assert "SUGGESTED COURSE OF ACTION" not in add_interpretation_tools(basic, tools)
    assert with_recipe.index(tools[-1].description) < with_recipe.index("SUGGESTED COURSE OF ACTION")
    assert with_recipe.index("SUGGESTED COURSE OF ACTION") < with_recipe.index("METHOD.")


# ---- parity with the reference loader
def test_the_loader_matches_saelens_on_the_shipped_files():
    # Pins: our JumpReLU and skip formulas equal SAELens on the real layer-12 files (skipped without them).
    pytest.importorskip("sae_lens")
    root = os.path.expanduser("~/wsp_data/scope/google--gemma-3-270m-it")
    if not os.path.exists(os.path.join(root, "manifest.json")):
        pytest.skip("the shipped artifact folder is not built (scripts/fetch_scope.py)")
    from sae_lens import SAE

    real = ScopeArtifacts(root)
    x = torch.randn(32, 640, generator=torch.Generator().manual_seed(0)) * 3
    for kind, release, sae_id in (
        ("sae", "gemma-scope-2-270m-it-res-all", "layer_12_width_16k_l0_big"),
        ("transcoder", "gemma-scope-2-270m-it-transcoders-all", "layer_12_width_16k_l0_big_affine"),
    ):
        try:
            reference = SAE.from_pretrained(release=release, sae_id=sae_id, device="cpu")
        except Exception as error:  # no network and no cache
            pytest.skip(f"SAELens could not load {sae_id}: {error}")
        ours = real.load(kind, 12)
        with torch.no_grad():
            assert torch.equal(reference.encode(x), ours.encode(x))
            assert torch.allclose(reference.forward(x), ours.reconstruct(x), atol=1e-4)


# ---- the audit record of what the agent was shown
def test_the_audit_record_holds_what_the_agent_was_shown_not_the_full_result(tmp_path, model_dir):
    # Pins: under the "exact only" feedback form the record's `shown` omits the log-prob fields the file still keeps.
    from wsp.harness.service.requests import FeedbackPolicy

    (tmp_path / "data").mkdir()
    context = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=2,
        dev_ids=["d1"],
        tools=[PythonTool(), ForwardPassTool(FeedbackPolicy("exact"))],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )
    try:
        text = call(
            context,
            "forward_pass",
            request={"type": "teacher_forced", "model": "original", "texts": ["a"], "return": {"token_logprobs": True}},
        )
        assert "mean_token_logprob" not in text
        saved = json.load(open(os.path.join(context.dir, "requests", "fwd_1.done.json")))
        record = [json.loads(line) for line in open(os.path.join(context.dir, "tool_calls.jsonl"))]
        shown = [r for r in record if r["kind"] == "forward"][0]["shown"]
        assert "mean_token_logprob" in saved and "mean_token_logprob" not in shown
    finally:
        context.close()


# ---- decode (free) and encode (charged)
def test_decode_is_free_and_equals_the_decoder_formula(scope_run, artifacts):
    # Pins: decode writes features @ w_dec + b_dec, and contribution without the bias, and runs no model.
    text = call(scope_run, "sae", action="decode", layer=1, feature_ids=[3, 7], feature_values=[2.0, -0.5])
    assert scope_run.ledger.used == 0 and not scope_run.fake_service.captures and "residual stream" in text
    folder = os.path.join(scope_run.dir, "work", "scope_info_1")
    scope = artifacts.load("sae", 1)
    expected = 2.0 * scope.w_dec[3] - 0.5 * scope.w_dec[7]
    assert np.allclose(np.load(os.path.join(folder, "contribution.npy")), expected.numpy(), atol=1e-6)
    assert np.allclose(np.load(os.path.join(folder, "decoded.npy")), (expected + scope.b_dec).numpy(), atol=1e-6)
    call(scope_run, "transcoder", action="decode", layer=2, feature_ids=[0])  # default value 1
    assert "MLP-output space" in call(scope_run, "transcoder", action="decode", layer=2, feature_ids=[1])


@pytest.mark.parametrize(
    "values",
    [[1.0], [1.0, 2.0, 3.0], [1.0, float("nan")], [1.0, float("inf")], [1.0, True], [1.0, 1e9], "x"],
)
def test_decode_refuses_values_that_do_not_match_the_features(scope_run, values):
    # Pins: one finite, bounded number per feature id; anything else is refused free.
    text = call(scope_run, "sae", action="decode", layer=1, feature_ids=[3, 7], feature_values=values)
    assert text.startswith("Refused (free)") and scope_run.ledger.used == 0


def test_encode_writes_every_active_feature_as_a_sparse_file_that_matches_the_encoder(scope_run, artifacts):
    # Pins: encode is one model call and its CSR files rebuild exactly the dense encoder output at each position.
    positions = [-1, 3]
    text = call(scope_run, "sae", action="encode", texts=TEXTS, layer=1, positions=positions)
    assert scope_run.ledger.used == 1 and "indptr.npy" in text and scope_run.fake_service.captures[0][3] == ("resid",)
    folder = os.path.join(scope_run.dir, "work", "scope_1", "layer_1")
    indptr, indices, values = (np.load(os.path.join(folder, f"{name}.npy")) for name in ("indptr", "indices", "values"))
    rows = json.load(open(os.path.join(folder, "rows.json")))
    assert len(rows) == len(TEXTS) * len(positions) and len(indptr) == len(rows) + 1
    _, captured = scope_run.fake_service.capture("original", TEXTS, [1], ["resid"], scope_run.store)
    scope = artifacts.load("sae", 1)
    for row_number, row in enumerate(rows):
        dense = np.zeros(scope.width, np.float32)
        span = slice(indptr[row_number], indptr[row_number + 1])
        dense[indices[span]] = values[span]
        index = row["position"] % len(captured[("resid", 1)][row["text"]])
        expected = scope.encode(captured[("resid", 1)][row["text"]][index : index + 1])[0].numpy()
        assert np.allclose(dense, expected, atol=1e-6) and row["active"] == int((expected > 0).sum())


def test_encode_limits_the_layers_per_call_and_the_rows_it_prints(scope_run, monkeypatch):
    # Pins: more distinct layers than the cap are refused free; rows beyond the printed limit stay in the files only.
    monkeypatch.setattr("wsp.harness.tools.scope.MAX_ENCODE_LAYERS", 1)
    refused = call(scope_run, "sae", action="encode", texts=TEXTS, layers=[1, 2], positions=[-1])
    assert refused.startswith("Refused (free)") and scope_run.ledger.used == 0
    monkeypatch.setattr("wsp.harness.tools.scope.MAX_ENCODE_ROWS_SHOWN", 1)
    text = call(scope_run, "sae", action="encode", texts=TEXTS, layers=[1], positions=[-1])
    assert "rows beyond the first 1 are only in the files" in text


def test_encode_covers_several_layers_in_one_model_call_with_a_folder_per_layer(scope_run, artifacts):
    # Pins: layers=[a, b] is one model call, one folder per layer, each matching that layer's encoder; too many refused.
    text = call(scope_run, "sae", action="encode", texts=TEXTS, layers=[2, 1], positions=[-1])
    assert scope_run.ledger.used == 1 and "layers [1, 2]" in text
    for layer in (1, 2):
        folder = os.path.join(scope_run.dir, "work", "scope_1", f"layer_{layer}")
        rows = json.load(open(os.path.join(folder, "rows.json")))
        assert len(rows) == len(TEXTS) and {row["layer"] for row in rows} == {layer}
        assert len(np.load(os.path.join(folder, "indptr.npy"))) == len(rows) + 1
    too_many = call(scope_run, "sae", action="encode", texts=TEXTS, layers=list(range(9)), positions=[-1])
    assert too_many.startswith("Refused (free)") and scope_run.ledger.used == 1


def test_encode_allows_many_positions_but_not_too_many(scope_run):
    # Pins: encode accepts up to 64 positions per text (files, not text) and refuses more, free.
    assert not call(
        scope_run, "sae", action="encode", texts=TEXTS[:1], layer=1, positions=list(range(2, 12))
    ).startswith("Refused")
    too_many = call(scope_run, "sae", action="encode", texts=TEXTS[:1], layer=2, positions=list(range(65)))
    assert too_many.startswith("Refused (free)") and scope_run.ledger.used == 1


def test_each_concrete_tool_defines_its_own_sites_and_the_base_cannot_be_used_alone():
    # Pins: the kind-specific behaviour lives in the concrete tool files; the shared base is abstract.
    from wsp.harness.tools.scope import ScopeTool

    assert SaeTool().sites() == ("resid", "resid") and TranscoderTool().sites() == ("mlp_in", "mlp_out")
    assert "residual stream" in SaeTool().space_note(5) and "MLP-output" in TranscoderTool().space_note(5)
    with pytest.raises(TypeError):
        ScopeTool()
