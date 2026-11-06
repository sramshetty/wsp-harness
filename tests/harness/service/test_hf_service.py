"""GPU tests for the real forward-pass service and the evaluator (skipped without CUDA or the cached model). They are
checked against INDEPENDENT computations."""

import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA", allow_module_level=True)
try:
    from wsp import model as wsp_model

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
    token_ids = torch.tensor([service.tok(text, add_special_tokens=True)["input_ids"]], device="cuda")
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
