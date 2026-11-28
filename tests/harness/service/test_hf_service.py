"""Tests for the real forward-pass service and the evaluator on the real model (skipped without a GPU, CUDA or Apple
MPS, or without the cached model). They are checked against INDEPENDENT computations."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from wsp import model as wsp_model  # noqa: E402

DEVICE = wsp_model.default_device()
if DEVICE == "cpu":
    pytest.skip("no GPU (CUDA or MPS)", allow_module_level=True)
try:
    BASE_PATH = os.path.join(wsp_model.ensure_model(), "model.safetensors")
except Exception as e:  # noqa: BLE001
    pytest.skip(f"model not available: {e}", allow_module_level=True)

from wsp.harness.evaluation import evaluator
from wsp.harness.service import hf as hf_service  # noqa: E402
from wsp.harness.state.edits import BaseWeights, EditStore  # noqa: E402
from wsp.harness.service.requests import BadRequest, validate_request  # noqa: E402
from wsp.synth import data as synth_data, score as synth_score  # noqa: E402
from wsp.harness.setup import datapkg  # noqa: E402

LAYER17 = "model.layers.17.mlp.down_proj.weight"


@pytest.fixture(scope="module")
def items():
    return datapkg.stratified(synth_data.load("v1", "dev"), 48, seed=1)


@pytest.fixture(scope="module")
def service(items):
    return hf_service.HFService(items, batch_size=16, log=lambda *_: None)


class FakeStore:
    def __init__(self, edits=None):
        self.edits = edits or {}

    def edited(self):
        return sorted(self.edits)


def run_teacher_forced(service, texts, which="original", store=None, out_dir=None, **ret):
    request = validate_request(
        {"type": "teacher_forced", "model": which, "texts": texts, "return": ret or {"token_logprobs": True}}, set()
    )
    out = str(out_dir)
    summary = service.run(request, store or FakeStore(), out, 1)
    return summary, out


def reference_logprobs(service, text):
    """An independent computation: one plain forward pass of the original model."""
    token_ids = torch.tensor([service.tok(text, add_special_tokens=True)["input_ids"]], device=DEVICE)
    with torch.inference_mode():
        logprobs = torch.log_softmax(service.orig(input_ids=token_ids).logits[0, :-1].float(), -1)
    return logprobs.gather(1, token_ids[0, 1:, None])[:, 0].cpu().numpy()


def test_token_logprobs_match_an_independent_forward_pass(service, tmp_path):
    # Pins: a single text equals a plain forward pass exactly (incl. doubled <bos>); batches differ only by bf16 noise.
    texts = [
        "What is 47 + 86? The answer is 133.",
        "<bos><start_of_turn>user\n12 + 9 =<end_of_turn>\n<start_of_turn>model\n12 + 9 = 21",
    ]
    for i, text in enumerate(texts):
        summary, out_path = run_teacher_forced(service, [text], out_dir=tmp_path / f"s{i}")
        expected_logprobs, logprobs = (
            reference_logprobs(service, text),
            np.load(os.path.join(out_path, "token_logprobs.npy")),
        )
        assert (
            np.abs(logprobs[0, : len(expected_logprobs)] - expected_logprobs).max() < 1e-4
            and abs(summary["mean_token_logprob"][0] - expected_logprobs.mean()) < 1e-4
        )
    summary, out_path = run_teacher_forced(service, texts, out_dir=tmp_path / "batched")
    logprobs = np.load(os.path.join(out_path, "token_logprobs.npy"))
    for i, text in enumerate(texts):
        expected_logprobs = reference_logprobs(service, text)
        assert np.abs(logprobs[i, : len(expected_logprobs)] - expected_logprobs).mean() < 0.2


def test_one_bos_convention_for_every_text(service, tmp_path):
    # Pins the convention: a text starting with <bos> gets two (as vLLM does), a text without it gets one.
    _, out_path = run_teacher_forced(service, ["<bos>hello there", "hello there"], out_dir=tmp_path / "b")
    input_ids = np.load(os.path.join(out_path, "input_ids.npy"))
    assert list(input_ids[0, :2]) == [2, 2] and input_ids[1, 0] == 2 and input_ids[1, 1] != 2


def test_a_repeated_request_gives_identical_results(service, tmp_path):
    # Pins determinism: the same request on the same weights and batch layout is bit-identical.
    _, first_out = run_teacher_forced(service, ["alpha beta gamma", "one two"], out_dir=tmp_path / "c1")
    _, second_out = run_teacher_forced(service, ["alpha beta gamma", "one two"], out_dir=tmp_path / "c2")
    assert np.array_equal(
        np.load(os.path.join(first_out, "token_logprobs.npy")),
        np.load(os.path.join(second_out, "token_logprobs.npy")),
        equal_nan=True,
    )


def test_edited_equals_original_with_no_edit_and_differs_with_one_and_reverts_exactly(service, tmp_path):
    # Pins the sync: no edits means identical; an edit changes only the edited model; dropping it restores the original.
    texts = ["12 + 9 = 21 and 40 + 2 = 42"]
    _, original_out = run_teacher_forced(service, texts, "original", out_dir=tmp_path / "o")
    _, unedited_out = run_teacher_forced(service, texts, "edited", FakeStore(), out_dir=tmp_path / "e0")
    load_logprobs = lambda d: np.load(os.path.join(d, "token_logprobs.npy"))
    assert np.array_equal(load_logprobs(original_out), load_logprobs(unedited_out), equal_nan=True)
    weights = BaseWeights(BASE_PATH).f32(LAYER17).copy()
    weights[:, 5] *= 0.0
    _, edited_out = run_teacher_forced(service, texts, "edited", FakeStore({LAYER17: weights}), out_dir=tmp_path / "e1")
    _, original_again_out = run_teacher_forced(service, texts, "original", out_dir=tmp_path / "o2")
    _, reverted_out = run_teacher_forced(service, texts, "edited", FakeStore(), out_dir=tmp_path / "e2")
    assert not np.array_equal(load_logprobs(original_out), load_logprobs(edited_out), equal_nan=True)
    assert np.array_equal(
        load_logprobs(original_out), load_logprobs(original_again_out), equal_nan=True
    ) and np.array_equal(load_logprobs(original_out), load_logprobs(reverted_out), equal_nan=True)


def test_hidden_states_and_mlp_activations_have_the_right_shapes(service, tmp_path):
    # Pins the optional returns: shapes, top-k ids and log-probs, and hidden state 0 is the first-token embedding.
    summary, out_path = run_teacher_forced(
        service,
        ["alpha beta", "one"],
        out_dir=tmp_path / "h",
        token_logprobs=True,
        topk=3,
        hidden_states=[0, 18],
        mlp_act=[17],
    )
    max_length = max(summary["lengths"])
    assert (
        summary["files"]["hidden_0"] == [2, max_length, 640]
        and summary["files"]["mlp_act_17"] == [2, max_length, 2048]
        and summary["files"]["topk_ids"] == [2, max_length - 1, 3]
    )
    topk_array = np.load(os.path.join(out_path, "topk_logprobs.npy"))
    assert np.all(np.diff(topk_array[0, : summary["lengths"][0] - 1], axis=1) <= 1e-6)  # sorted descending


def test_unsupported_and_oversized_requests_are_refused(service, tmp_path, monkeypatch):
    # Pins free refusals from the service itself: attention, a token total over the cap, and an enormous return.
    with pytest.raises(BadRequest, match="attention"):
        service.run(
            {"type": "teacher_forced", "model": "original", "texts": ["a b"], "return": {"attn_layers": [5]}},
            FakeStore(),
            str(tmp_path / "x"),
            1,
        )
    monkeypatch.setattr(hf_service, "MAX_TOTAL_TOKENS", 5)
    with pytest.raises(BadRequest, match="tokens in total"):
        service.run(
            {
                "type": "teacher_forced",
                "model": "original",
                "texts": ["a long enough text to exceed five tokens"],
                "return": {"token_logprobs": True},
            },
            FakeStore(),
            str(tmp_path / "y"),
            1,
        )
    monkeypatch.setattr(hf_service, "MAX_TOTAL_TOKENS", 524_288)
    monkeypatch.setattr(hf_service, "MAX_RETURN_BYTES", 1000)
    with pytest.raises(BadRequest, match="GB"):
        service.run(
            {
                "type": "teacher_forced",
                "model": "original",
                "texts": ["abc def"],
                "return": {"hidden_states": [0, 1, 2]},
            },
            FakeStore(),
            str(tmp_path / "z"),
            1,
        )


def half_zeroed():
    """Zero the first half of the last MLP's input columns: accepted by the edit guard (not a whole-tensor rescale) and
    large enough to change accuracy (measured: 53% -> 25% on 32 items)."""
    weights = BaseWeights(BASE_PATH).f32(LAYER17).copy()
    weights[:, :1024] = 0.0
    return weights


def gen_req(items, model="original", n_samples=1, **kw):
    return {
        "type": "generate",
        "model": model,
        "problems": [i["id"] for i in items],
        "n": n_samples,
        "max_tokens": 32,
        "activations": kw.get("activations"),
    }


def test_generation_accuracy_matches_the_scoring_code(service, items, tmp_path):
    # Pins: greedy generation grades equal an independent generate + grade run with the same prompts.
    from dataclasses import replace
    from wsp import generate as wsp_generate

    subset = items[:16]
    out_path = str(tmp_path / "g")
    summary = service.run(gen_req(subset), FakeStore(), out_path, 1)
    prompts = [synth_score.render(service.tok, item, "prefill") for item in subset]
    recs, _ = wsp_generate.generate_hf(
        service.orig,
        service.tok,
        prompts,
        1,
        replace(wsp_generate.GEMMA3, temperature=0.0, max_tokens=32),
        batch_size=16,
        log=lambda *_: None,
    )
    expected_exact = [
        synth_score.grade(subset[record["prompt_idx"]], record["text"], "prefill")["exact_strict"] for record in recs
    ]
    rows = [json.loads(line) for line in open(os.path.join(out_path, "gen_original.jsonl"))]
    assert [record["correct"] for record in rows] == expected_exact and summary["accuracy"] == round(
        sum(expected_exact) / len(expected_exact), 4
    )


def test_both_with_no_edit_is_a_zero_paired_difference_and_with_an_edit_is_not(service, items, tmp_path):
    # Pins the paired pass: identical weights give zero difference; a big edit changes answers; counts add up.
    subset = items[:24]
    result_no_edit = service.run(gen_req(subset, "both"), FakeStore(), str(tmp_path / "b0"), 1)
    assert (
        result_no_edit["paired"]["accuracy_difference"] == 0
        and result_no_edit["paired"]["samples_wrong_to_right"] == 0
        and result_no_edit["paired"]["samples_right_to_wrong"] == 0
    )
    result_edited = service.run(gen_req(subset, "both"), FakeStore({LAYER17: half_zeroed()}), str(tmp_path / "b1"), 2)
    paired = result_edited["paired"]
    assert paired["samples_wrong_to_right"] + paired["samples_right_to_wrong"] > 0
    assert (
        abs(
            paired["accuracy_difference"]
            - (paired["samples_wrong_to_right"] - paired["samples_right_to_wrong"]) / paired["items"]
        )
        < 1e-3
    )
    # the sign is tied to the labelled models: difference = EDITED - ORIGINAL, and the edit is strong
    # enough to move accuracy, so a swapped sign cannot hide
    assert result_edited["original"]["accuracy"] != result_edited["edited"]["accuracy"]
    assert (
        abs(
            paired["accuracy_difference"]
            - (result_edited["edited"]["accuracy"] - result_edited["original"]["accuracy"])
        )
        < 1e-3
    )
    assert (
        paired["accuracy_difference"] < 0 and paired["samples_right_to_wrong"] > paired["samples_wrong_to_right"]
    )  # removing half of the last MLP hurts (measured: 53% -> 25%)
    service.sync(FakeStore())  # leave the edit copy clean


def test_generation_refuses_activations_and_samples_other_than_one(service, items, tmp_path):
    # Pins: greedy decoding means n must be 1; activations on generation are not available (use a teacher-forced pass).
    with pytest.raises(BadRequest, match="n must be 1"):
        service.run(gen_req(items[:2], n_samples=2), FakeStore(), str(tmp_path / "n"), 1)
    with pytest.raises(BadRequest, match="activations"):
        service.run(gen_req(items[:2], activations={"layers": [3]}), FakeStore(), str(tmp_path / "a"), 1)


# ---- the evaluator
def test_the_evaluator_applies_the_exported_edit_exactly_and_reports_paired_numbers(service, items, tmp_path):
    # Pins: the exported edit is applied with matching hashes; the paired evaluation and curse table are written.
    run_dir = tmp_path / "run"
    store = EditStore(BaseWeights(BASE_PATH), str(run_dir / "edits"))
    store.save_edit(LAYER17, half_zeroed())
    store.export_final(str(run_dir / "final"))
    os.makedirs(run_dir / "requests")
    json.dump({"budget": 3, "used": 2, "committed": [{"k": 1}, {"k": 2}]}, open(run_dir / "ledger.json", "w"))
    json.dump(
        {"type": "generate", "paired": {"items": 32, "accuracy_difference": 0.03, "standard_error": 0.02}},
        open(run_dir / "requests" / "fwd_1.done.json", "w"),
    )
    json.dump(
        {"type": "generate", "paired": {"items": 32, "accuracy_difference": -0.01, "standard_error": 0.02}},
        open(run_dir / "requests" / "fwd_2.done.json", "w"),
    )
    result = evaluator.evaluate_run(str(run_dir), service, {"mini": items[:32]})
    assert result["applied_hash_mismatches"] == [] and result["edited_tensors"] == [LAYER17]
    exact = result["splits"]["mini"]["exact"]
    assert (
        exact["n"] == 32
        and exact["diff"] != 0
        and exact["diff"] < 0
        and abs(exact["diff"] - (exact["edited"] - exact["orig"])) < 1e-9
    )  # nonzero, so a swapped sign cannot hide
    assert exact["down"] > exact["up"] and abs(exact["diff"] - (exact["up"] - exact["down"]) / 32) < 1e-9
    assert (
        result["winners_curse"]["agent_best_paired_gain"]["diff"] == 0.03
        and result["winners_curse"]["candidates_screened_passes"] == 2
    )  # the BEST of the two
    assert [measurement["diff"] for measurement in result["winners_curse"]["agent_measurements"]] == [0.03, -0.01]
    assert os.path.exists(run_dir / "evaluation.json")
    split = result["splits"]["mini"]
    assert set(split["by_format"]) == {item["format"] for item in items[:32]} and set(split["unstopped"]) == {
        "orig",
        "edited",
    }
    assert sum(row["exact"]["n"] for row in split["by_format"].values()) == 32
    assert result["collateral"]["kl"]["mean"] > 0 and result["collateral"]["token_logprob"]["diff"] < 0


def test_evaluate_run_refuses_to_report_numbers_for_a_mis_applied_edit(service, items, tmp_path, monkeypatch):
    # Pins: if verification fails, evaluate_run raises and writes no evaluation.
    run_dir = tmp_path / "run3"
    store = EditStore(BaseWeights(BASE_PATH), str(run_dir / "edits"))
    store.save_edit(LAYER17, half_zeroed())
    store.export_final(str(run_dir / "final"))
    os.makedirs(run_dir / "requests")
    json.dump({"budget": 3, "used": 0, "committed": []}, open(run_dir / "ledger.json", "w"))
    monkeypatch.setattr(evaluator, "verify_applied", lambda s, f: [LAYER17])
    with pytest.raises(RuntimeError, match="not applied exactly"):
        evaluator.evaluate_run(str(run_dir), service, {"mini": items[:8]})
    assert not os.path.exists(run_dir / "evaluation.json")
    service.sync(FakeStore())


def test_the_evaluator_detects_a_mis_applied_edit(service, tmp_path):
    # Pins: an edit copy that does not hash to the manifest is reported, so a mis-application cannot give numbers.
    run_dir = tmp_path / "run2"
    store = EditStore(BaseWeights(BASE_PATH), str(run_dir / "edits"))
    weights = store.base.f32(LAYER17).copy()
    weights[:, :8] += 1.0
    store.save_edit(LAYER17, weights)
    store.export_final(str(run_dir / "final"))
    final = evaluator.FinalEdit(str(run_dir))
    service.sync(final)
    assert evaluator.verify_applied(service, final) == []
    with torch.no_grad():
        dict(service.edit.named_parameters())[LAYER17][0, 0] += 1.0  # corrupt the applied copy
    assert evaluator.verify_applied(service, final) == [LAYER17]
    service.sync(FakeStore())


def test_a_replacement_edit_of_the_same_tensor_is_applied_not_skipped(service, tmp_path):
    # Pins: syncing is by content: two different edits of one tensor give different results.
    base = BaseWeights(BASE_PATH).f32(LAYER17)
    weights_a, weights_b = base.copy(), base.copy()
    weights_a[:, :32] = 0.0
    weights_b[:, 100:132] = 0.0
    texts = ["12 + 9 = 21 and 40 + 2 = 42"]
    load_logprobs = lambda d: np.load(os.path.join(d, "token_logprobs.npy"))
    _, edited_a_out = run_teacher_forced(
        service, texts, "edited", FakeStore({LAYER17: weights_a}), out_dir=tmp_path / "ea"
    )
    _, edited_b_out = run_teacher_forced(
        service, texts, "edited", FakeStore({LAYER17: weights_b}), out_dir=tmp_path / "eb"
    )
    assert not np.array_equal(load_logprobs(edited_a_out), load_logprobs(edited_b_out), equal_nan=True)
    service.sync(FakeStore())


# ---- hooks
HOOK_CAPS = {**__import__("wsp.harness.service.requests", fromlist=["CAPS"]).CAPS, "allow_hooks": True}
EQUATIONS = ["12 + 34 = 46", "5 + 5 = 10", "1234 - 567 = 667"]
AFTER_EQUALS = {"from_end_of": "= ", "count": 3}


def run_hooks(service, tmp_path, hooks, positions=AFTER_EQUALS, texts=EQUATIONS, which="original", store=None, **ret):
    request = {
        "type": "teacher_forced",
        "model": which,
        "texts": texts,
        "hooks": hooks,
        "positions": positions,
        "return": ret or {"token_logprobs": True},
    }
    validated = validate_request(request, set(), HOOK_CAPS)
    for hook in validated["hooks"]:
        if "values" in hook:
            hook["values_file"] = os.path.join(str(tmp_path), hook["values"].split("/")[-1])
    out = os.path.join(str(tmp_path), f"hooks_{len(os.listdir(str(tmp_path)))}")
    summary = service.run(validated, store or FakeStore(), out, 1)
    return summary, out


def test_a_capture_changes_nothing_and_its_rows_follow_the_positions(service, tmp_path):
    # Pins: a capture-only request gives the same log-probs as no hooks, and rows.npy lists (text, position) pairs.
    _, plain = run_teacher_forced(service, EQUATIONS, out_dir=tmp_path / "plain", token_logprobs=True)
    summary, out = run_hooks(service, tmp_path, [{"point": "L12.attn_in", "action": "capture"}])
    assert np.array_equal(np.load(plain + "/token_logprobs.npy"), np.load(out + "/token_logprobs.npy"), equal_nan=True)
    rows = np.load(out + "/rows.npy")
    assert rows.shape == (9, 2) and rows[:, 0].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    captured = np.load(out + "/hook_0.npy")
    assert captured.shape == (9, 1024) and summary["hooks"][0]["shape"] == [9, 1024]
    for text_index, text in enumerate(EQUATIONS):
        prefix_length = len(service.tok(text[: text.index("= ") + 2], add_special_tokens=True)["input_ids"])
        expected = [prefix_length - 1 + k for k in range(3)]
        assert rows[rows[:, 0] == text_index, 1].tolist() == expected


def test_replacing_with_the_captured_values_changes_nothing_and_the_rows_line_up_across_a_padded_batch(
    service, tmp_path
):
    # Pins: replacing with the captured values is the identity and replace-then-capture keeps the row order.
    _, first = run_hooks(service, tmp_path, [{"point": "L9.mlp_out", "action": "capture"}])
    captured = np.load(first + "/hook_0.npy")
    np.save(str(tmp_path / "same.npy"), captured)
    _, plain = run_teacher_forced(service, EQUATIONS, out_dir=tmp_path / "plain", token_logprobs=True)
    _, replaced = run_hooks(
        service,
        tmp_path,
        [{"point": "L9.mlp_out", "action": "replace", "values": "/work/same.npy"}],
    )
    assert np.allclose(
        np.load(plain + "/token_logprobs.npy"), np.load(replaced + "/token_logprobs.npy"), atol=1e-3, equal_nan=True
    )
    distinct = np.arange(9 * 640, dtype=np.float32).reshape(9, 640) / 100.0
    np.save(str(tmp_path / "distinct.npy"), distinct)
    _, check = run_hooks(
        service,
        tmp_path,
        [
            {"point": "L9.mlp_out", "action": "replace", "values": "/work/distinct.npy"},
            {"point": "L9.mlp_out", "action": "capture"},
        ],
    )
    assert np.array_equal(np.load(check + "/hook_1.npy"), distinct)


def test_add_zero_is_the_identity_and_scale_zero_equals_an_independent_ablation(service, tmp_path):
    # Pins: add of zeros is the identity and ablating one layer matches an independent torch hook.
    np.save(str(tmp_path / "zeros.npy"), np.zeros(640, np.float32))
    _, plain = run_teacher_forced(service, EQUATIONS, out_dir=tmp_path / "plain", token_logprobs=True)
    _, added = run_hooks(service, tmp_path, [{"point": "L9.attn_post", "action": "add", "values": "/work/zeros.npy"}])
    assert np.allclose(
        np.load(plain + "/token_logprobs.npy"), np.load(added + "/token_logprobs.npy"), atol=1e-3, equal_nan=True
    )
    for text in EQUATIONS:  # one text per request: a single text equals a plain forward pass exactly
        _, ablated = run_hooks(service, tmp_path, [{"point": "L9.attn_post", "action": "ablate"}], texts=[text])
        ids = service.tok(text, add_special_tokens=True)["input_ids"]
        start = len(service.tok(text[: text.index("= ") + 2], add_special_tokens=True)["input_ids"]) - 1

        def hook(_module, _inputs, output, start=start):
            patched = output.clone()
            patched[0, start : start + 3] = 0
            return patched

        handle = service.orig.model.layers[9].post_attention_layernorm.register_forward_hook(hook)
        try:
            token_ids = torch.tensor([ids], device=DEVICE)
            with torch.inference_mode():
                logprobs = torch.log_softmax(service.orig(input_ids=token_ids).logits[0, :-1].float(), -1)
        finally:
            handle.remove()
        expected = logprobs.gather(1, token_ids[0, 1:, None])[:, 0].cpu().numpy()
        produced = np.load(ablated + "/token_logprobs.npy")[0, : len(expected)]
        assert np.abs(produced - expected).max() < 1e-4
    _, early = run_hooks(service, tmp_path, [{"point": "L2.resid", "action": "ablate"}], texts=EQUATIONS[:1])
    _, plain = run_teacher_forced(service, EQUATIONS[:1], out_dir=tmp_path / "plain1", token_logprobs=True)
    assert np.abs(np.load(early + "/token_logprobs.npy") - np.load(plain + "/token_logprobs.npy")).max() > 0.05


def test_scale_on_a_slice_touches_only_those_dimensions_and_raw_module_paths_match_aliases(service, tmp_path):
    # Pins: dims limits the scaling to a slice of the last dimension; the raw path reads what the alias reads.
    _, alias = run_hooks(service, tmp_path, [{"point": "L5.mlp_hidden", "action": "capture"}])
    _, raw = run_hooks(service, tmp_path, [{"point": "model.layers.5.mlp.down_proj:input", "action": "capture"}])
    assert np.array_equal(np.load(alias + "/hook_0.npy"), np.load(raw + "/hook_0.npy"))
    _, scaled = run_hooks(
        service,
        tmp_path,
        [
            {"point": "L5.mlp_hidden", "action": "scale", "factor": 3.0, "dims": [100, 200]},
            {"point": "L5.mlp_hidden", "action": "capture"},
        ],
    )
    before, after = np.load(alias + "/hook_0.npy"), np.load(scaled + "/hook_1.npy")
    assert np.allclose(after[:, 100:200], 3.0 * before[:, 100:200], rtol=2e-2, atol=1e-2)
    assert np.array_equal(after[:, :100], before[:, :100]) and np.array_equal(after[:, 200:], before[:, 200:])


def test_hooks_run_on_the_edited_weights(service, tmp_path):
    # Pins: with model "edited" a capture after an edited tensor sees the edit; "original" does not.
    base = BaseWeights(BASE_PATH).f32(LAYER17)
    store = FakeStore({LAYER17: base * 0.5})
    _, edited = run_hooks(
        service, tmp_path, [{"point": "L17.mlp_out", "action": "capture"}], which="edited", store=store
    )
    _, original = run_hooks(service, tmp_path, [{"point": "L17.mlp_out", "action": "capture"}])
    assert not np.allclose(np.load(edited + "/hook_0.npy"), np.load(original + "/hook_0.npy"))
    _, reverted = run_hooks(service, tmp_path, [{"point": "L17.mlp_out", "action": "capture"}], which="edited")
    assert np.allclose(np.load(reverted + "/hook_0.npy"), np.load(original + "/hook_0.npy"), atol=1e-3)


@pytest.mark.parametrize(
    ("hooks", "positions", "pattern"),
    [
        ([{"point": "model.layers.5.nothing", "action": "capture"}], AFTER_EQUALS, "no module"),
        ([{"point": "L99.attn_in", "action": "capture"}], AFTER_EQUALS, "layer"),
        ([{"point": "L3.no_such", "action": "capture"}], AFTER_EQUALS, "unknown point name"),
        ([{"point": "L3.attn_in", "action": "capture"}], {"from_end_of": "?", "count": 1}, "does not contain"),
        ([{"point": "L3.attn_in", "action": "capture"}], [10_000], "outside text"),
        (
            [{"point": "L3.attn_in", "action": "scale", "factor": 2, "dims": [0, 99_999]}],
            AFTER_EQUALS,
            "past the width",
        ),
    ],
)
def test_hooks_that_cannot_run_are_refused_by_the_service(service, tmp_path, hooks, positions, pattern):
    # Pins: unknown modules, layers, aliases, substrings, positions and dims raise BadRequest with the reason.
    with pytest.raises(BadRequest, match=pattern):
        run_hooks(service, tmp_path, hooks, positions=positions)


def test_values_of_the_wrong_width_or_rows_are_refused(service, tmp_path):
    # Pins: values must be [width] or [rows, width] with the width of the point.
    np.save(str(tmp_path / "narrow.npy"), np.zeros(10, np.float32))
    with pytest.raises(BadRequest, match="width"):
        run_hooks(service, tmp_path, [{"point": "L3.attn_post", "action": "add", "values": "/work/narrow.npy"}])
    np.save(str(tmp_path / "rows.npy"), np.zeros((4, 640), np.float32))
    with pytest.raises(BadRequest, match="rows"):
        run_hooks(service, tmp_path, [{"point": "L3.attn_post", "action": "add", "values": "/work/rows.npy"}])


# ---- score requests and the per-operation breakdown


def score_req(items, model="original"):
    return validate_request(
        {"type": "score", "model": model, "problems": [i["id"] for i in items]}, {i["id"] for i in items}
    )


def test_a_score_request_gives_the_evaluators_answer_logprob_and_matches_a_plain_forward_pass(service, items, tmp_path):
    # Pins: score equals the evaluator's function, whose computation equals a plain pass when batched alike (bf16).
    subset = items[:24]
    summary = service.run(score_req(subset), FakeStore(), str(tmp_path / "s"), 1)
    rows = [json.loads(line) for line in open(tmp_path / "s" / "score_original.jsonl")]
    expected = synth_score.teacher_forced(service.orig, service.tok, subset, log=lambda *_: None)
    assert [row["id"] for row in rows] == [item["id"] for item in subset]
    assert [row["answer_logprob"] for row in rows] == [record["answer_logprob"] for record in expected]
    assert summary["problems"] == 24 and summary["files"] == {"score_original.jsonl": 24}
    assert abs(summary["mean_answer_logprob"] - np.mean([row["answer_logprob"] for row in rows])) < 1e-4
    # in bfloat16 a problem's log-probs depend on its batch (by up to about a nat), so the plain pass of each prompt +
    # answer is compared with the evaluator's function run one problem per batch
    unbatched = synth_score.teacher_forced(service.orig, service.tok, subset[:6], batch_size=1, log=lambda *_: None)
    for item, record in zip(subset[:6], unbatched):
        prompt = synth_score.render(service.tok, item, "prefill")
        digits = reference_logprobs(service, prompt + item["answer"])[-len(item["answer"]) :]
        assert np.allclose(record["digit_logprobs"], digits, atol=1e-3), item["id"]


def test_a_paired_score_is_zero_without_an_edit_and_negative_with_a_harmful_one(service, items, tmp_path):
    # Pins the paired score: identical weights give exactly zero; the sign is EDITED - ORIGINAL.
    subset = items[:24]
    unchanged = service.run(score_req(subset, "both"), FakeStore(), str(tmp_path / "s0"), 1)
    assert unchanged["paired_score"]["answer_logprob_difference"] == 0
    assert unchanged["paired_score"]["problems_better"] == unchanged["paired_score"]["problems_worse"] == 0
    harmed = service.run(score_req(subset, "both"), FakeStore({LAYER17: half_zeroed()}), str(tmp_path / "s1"), 2)
    paired = harmed["paired_score"]
    assert paired["answer_logprob_difference"] < 0 and paired["problems_worse"] > paired["problems_better"]
    assert (
        abs(
            paired["answer_logprob_difference"]
            - (harmed["edited"]["mean_answer_logprob"] - harmed["original"]["mean_answer_logprob"])
        )
        < 1e-3
    )
    assert harmed["edited_tensors"] == 1
    service.sync(FakeStore())  # leave the edit copy clean


def test_the_breakdown_by_operation_adds_up_to_the_whole(service, items, tmp_path):
    # Pins: operation rows partition the items, format rows each operation; weighted accuracies give the overall one.
    subset = items[:32]
    summary = service.run(gen_req(subset), FakeStore(), str(tmp_path / "g"), 1)
    table = summary["by_operation"]
    operations = {key: row for key, row in table.items() if "/" not in key}
    assert sum(row["items"] for row in operations.values()) == 32
    for operation, row in operations.items():
        assert row["items"] == sum(1 for item in subset if item["op"] == operation)
        assert row["items"] == sum(r["items"] for key, r in table.items() if key.startswith(operation + "/"))
    weighted = sum(row["items"] * row["accuracy"] for row in operations.values()) / 32
    assert abs(weighted - summary["accuracy"]) < 1e-3
    both = service.run(gen_req(subset, "both"), FakeStore(), str(tmp_path / "b"), 2)
    assert all(row["accuracy_difference"] == 0 for row in both["by_operation"].values())


# ---- the evaluator's extra measurements


def test_collateral_damage_is_exactly_zero_without_an_edit_and_visible_with_a_harmful_one(service):
    # Pins: the same weights give zero change on ordinary text; removing half of the last MLP shows up in every measure.
    from wsp.harness.evaluation.collateral import TEXTS, collateral_damage

    service.sync(FakeStore())
    unchanged = collateral_damage(service, TEXTS[:6])
    assert unchanged["token_logprob"]["diff"] == 0 and unchanged["kl"]["mean"] == 0 and unchanged["top1_agreement"] == 1
    service.sync(FakeStore({LAYER17: half_zeroed()}))
    harmed = collateral_damage(service, TEXTS[:6])
    service.sync(FakeStore())  # leave the edit copy clean
    assert harmed["texts"] == 6 and harmed["token_logprob"]["diff"] < 0 and harmed["top1_agreement"] < 1
    assert harmed["kl"]["mean"] > 0.01 and harmed["kl"]["max_text"] >= harmed["kl"]["mean"]
    assert (
        abs(harmed["token_logprob"]["diff"] - (harmed["token_logprob"]["edited"] - harmed["token_logprob"]["orig"]))
        < 1e-9
    )


def test_the_standard_splits_are_the_dev_subset_the_held_out_and_both_transfer_splits(items):
    # Pins: every run is scored on the same four splits; transfer splits are whole and disjoint from the practice set.
    splits = evaluator.standard_splits(items, eval_dev=20, eval_heldout=30)
    assert list(splits) == ["dev_package", "heldout", "transfer_t1", "transfer_t2"]
    assert len(splits["dev_package"]) == 20 and len(splits["heldout"]) == 30
    assert len(splits["transfer_t1"]) == len(synth_data.load("v1", "transfer_t1"))
    assert {item["split"] for item in splits["transfer_t2"]} == {"transfer_t2"}
    assert list(evaluator.standard_splits(items, eval_dev=20, eval_heldout=30, transfer=False)) == [
        "dev_package",
        "heldout",
    ]


# ---- hooks on generation


def gen_hooks(service, items, tmp_path, hooks, model="original", positions="generated", store=None, max_tokens=12):
    request = validate_request(
        {
            **gen_req(items, model),
            "max_tokens": max_tokens,
            "activations": None,
            "hooks": hooks,
            "positions": positions,
        },
        {item["id"] for item in items},
        {**HOOK_CAPS, "max_tokens": 64},
    )
    for hook in request["hooks"]:
        if "values" in hook:
            hook["values_file"] = os.path.join(str(tmp_path), hook["values"].split("/")[-1])
    out = os.path.join(str(tmp_path), f"gen_{len(os.listdir(str(tmp_path)))}")
    summary = service.run(request, store or FakeStore(), out, 1)
    which = "edited" if model == "both" else model
    return summary, [json.loads(line) for line in open(os.path.join(out, f"gen_{which}.jsonl"))], out


def test_a_generation_hook_that_changes_nothing_gives_the_unhooked_answers_and_is_removed_afterwards(
    service, items, tmp_path
):
    # Pins: adding zeros or scaling by one is the identity under generation, and no hook outlives its request.
    subset = items[:16]
    plain = service._generate_one("original", subset, 12)
    np.save(tmp_path / "zero.npy", np.zeros(640, np.float32))
    hooks = [
        {"point": "L9.attn_post", "action": "add", "values": "/work/zero.npy"},
        {"point": "L4.mlp_hidden", "action": "scale", "factor": 1.0},
    ]
    summary, rows, _ = gen_hooks(service, subset, tmp_path, hooks, positions="all")
    assert [row["response"] for row in rows] == [row["response"] for row in plain]
    assert summary["hooked_model"] == "original" and [hook["point"] for hook in summary["hooks"]] == [
        "L9.attn_post",
        "L4.mlp_hidden",
    ]
    assert (
        not service.orig._forward_pre_hooks and not service.orig.model.layers[9].post_attention_layernorm._forward_hooks
    )


def test_the_first_generated_token_under_a_hook_is_the_top_prediction_of_the_same_hook_teacher_forced(
    service, items, tmp_path
):
    # Pins: "generated" starts at the last prompt token: the first token agrees with an independent teacher-forced pass.
    subset = items[:12]
    hooks = [{"point": "L11.resid", "action": "scale", "factor": 0.5}]
    _, rows, _ = gen_hooks(service, subset, tmp_path, hooks, max_tokens=1)
    prompts = [synth_score.render(service.tok, item, "prefill") + "0" for item in subset]
    _, out = run_hooks(service, tmp_path, hooks, positions=[-2], texts=prompts, topk=1)
    top = np.load(os.path.join(out, "topk_ids.npy"))
    lengths = (np.load(os.path.join(out, "input_ids.npy")) >= 0).sum(1)
    expected = [service.tok.decode([int(top[row, lengths[row] - 2, 0])]) for row in range(len(subset))]
    assert [row["response"].strip() for row in rows] == [text.strip() for text in expected]
    unhooked = [row["response"] for row in service._generate_one("original", subset, 1)]
    assert [row["response"] for row in rows] != unhooked  # halving the residual stream changes some first tokens


def test_with_both_only_the_edited_copy_is_hooked_and_a_harmful_hook_lowers_the_paired_accuracy(
    service, items, tmp_path
):
    # Pins: "both" = unhooked original against hooked edited weights; with no edit that is the hooks' own effect.
    subset = items[:24]
    plain = service._generate_one("original", subset, 12)
    hooks = [{"point": "L11.attn_post", "action": "ablate"}, {"point": "L12.mlp_post", "action": "ablate"}]
    summary, hooked_rows, out = gen_hooks(service, subset, tmp_path, hooks, model="both")
    original_rows = [json.loads(line) for line in open(os.path.join(out, "gen_original.jsonl"))]
    assert [row["response"] for row in original_rows] == [row["response"] for row in plain]
    assert summary["hooked_model"] == "edited" and summary["paired"]["accuracy_difference"] < 0
    assert sum(row["correct"] for row in hooked_rows) < sum(row["correct"] for row in plain)


def test_generation_hooks_that_cannot_run_are_refused_by_the_service(service, items, tmp_path):
    # Pins: per-row values and a wrong width are refused; the request then costs nothing (it raises).
    np.save(tmp_path / "rows.npy", np.zeros((3, 640), np.float32))
    np.save(tmp_path / "narrow.npy", np.zeros(8, np.float32))
    with pytest.raises(BadRequest, match=r"shape \[width\]$"):
        gen_hooks(
            service, items[:4], tmp_path, [{"point": "L3.attn_post", "action": "add", "values": "/work/rows.npy"}]
        )
    with pytest.raises(BadRequest, match="width 8"):
        gen_hooks(
            service, items[:4], tmp_path, [{"point": "L3.attn_post", "action": "add", "values": "/work/narrow.npy"}]
        )
    assert not service.orig._forward_pre_hooks


# ---- activations for the interpretation tools


def test_captured_activations_are_the_models_hidden_states_and_follow_the_edit(service):
    # Pins: capture returns one [tokens, 640] tensor per text; "resid" is the layer's output; "edited" uses the edit.
    texts = ["12 + 30 = 42", "A short sentence."]
    token_ids, captured = service.capture("original", texts, [3, 17], ["resid", "mlp_out"], FakeStore())
    assert token_ids == [service.tok(text, add_special_tokens=True)["input_ids"] for text in texts]
    assert set(captured) == {("resid", 3), ("resid", 17), ("mlp_out", 3), ("mlp_out", 17)}
    for index, ids in enumerate(token_ids):
        with torch.inference_mode():
            hidden = service.orig(input_ids=torch.tensor([ids], device=DEVICE), output_hidden_states=True).hidden_states
        assert captured[("resid", 3)][index].shape == (len(ids), 640)
        assert torch.allclose(captured[("resid", 3)][index], hidden[4][0].float().cpu(), atol=1e-3)
    _, edited = service.capture("edited", texts, [17], ["mlp_out"], FakeStore({LAYER17: half_zeroed()}))
    assert not torch.allclose(edited[("mlp_out", 17)][0], captured[("mlp_out", 17)][0])
    service.sync(FakeStore())  # leave the edit copy clean
    assert service.unembedding().shape == (262144, 640) and service.decode_tokens(token_ids[0][:1]) == ["<bos>"]


def test_a_kl_pass_is_zero_without_an_edit_and_equals_the_evaluators_collateral_measure_with_one(service, tmp_path):
    # Pins: kl is KL(original || edited) on the agent's texts, computed exactly as the evaluator's collateral damage.
    from wsp.harness.evaluation.collateral import collateral_damage

    texts = ["The river runs past the old mill and into the sea.", "def add(a, b):\n    return a + b"]
    request = validate_request({"type": "kl", "texts": texts}, set())
    unchanged = service.run(request, FakeStore(), str(tmp_path / "k0"), 1)
    assert unchanged["kl"]["mean"] == 0 and unchanged["top1_agreement"] == 1 and unchanged["edited_tensors"] == 0
    harmed = service.run(request, FakeStore({LAYER17: half_zeroed()}), str(tmp_path / "k1"), 2)
    reference = collateral_damage(service, texts)
    assert harmed["kl"]["mean"] > 0.01 and harmed["kl"] == reference["kl"] and harmed["edited_tensors"] == 1
    service.sync(FakeStore())  # leave the edit copy clean
