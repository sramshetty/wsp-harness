"""Tests for forward-pass request validation and the feedback-form filter. Each test says what it pins."""

import pytest

from fakes import FakeService
from wsp.harness.service.requests import CAPS, BadRequest, FeedbackPolicy, validate_request

DEV = {"d1", "d2", "d3"}
GEN = {"type": "generate", "model": "both", "problems": ["d1", "d2"], "n": 4}
TF = {"type": "teacher_forced", "model": "original", "texts": ["Hello world"], "return": {"token_logprobs": True}}


def test_valid_requests_get_defaults_filled():
    # Pins: a valid generate request is normalized (max_tokens defaults to 8,192); a valid teacher-forced one passes.
    assert validate_request(GEN, DEV)["max_tokens"] == 8192
    assert validate_request(TF, DEV)["texts"] == ["Hello world"]


def test_generation_cannot_take_a_prompt_or_unknown_fields():
    # Pins: a free prompt or any unknown field is refused, with a pointer to the allowed way to probe.
    with pytest.raises(BadRequest, match="no prompt field"):
        validate_request({**GEN, "prompt": "Solve it"}, DEV)
    with pytest.raises(BadRequest, match="unknown field"):
        validate_request({**GEN, "temperature": 0.1}, DEV)


def test_teacher_forced_accepts_arbitrary_texts_but_not_unknown_return_keys():
    # Pins: free-text probing for log-probs and activations is allowed (any text), nothing else.
    assert validate_request({**TF, "texts": ["a custom prompt + answer", "<bos>raw"]}, DEV)
    with pytest.raises(BadRequest, match="return"):
        validate_request({**TF, "return": {"gradients": True}}, DEV)


def test_a_kl_request_takes_texts_and_nothing_else():
    # Pins: kl is over the agent's texts (no model, no return), within the same text caps as teacher_forced.
    assert validate_request({"type": "kl", "texts": ["some prose"]}, DEV) == {"type": "kl", "texts": ["some prose"]}
    for bad, pattern in (
        ({"type": "kl", "texts": []}, "non-empty"),
        ({"type": "kl", "texts": ["a"], "model": "edited"}, "unknown field"),
        ({"type": "kl", "texts": ["a"] * (CAPS["texts"] + 1)}, "exceeds the limit"),
    ):
        with pytest.raises(BadRequest, match=pattern):
            validate_request(bad, DEV)


SCORE = {"type": "score", "model": "both", "problems": ["d1", "d2"]}


def test_a_score_request_takes_practice_ids_and_nothing_else():
    # Pins: score is by problem id (no texts, no prompt), each id once, within the answers cap, dev ids only.
    assert validate_request(SCORE, DEV) == SCORE
    for bad, pattern in (
        ({**SCORE, "texts": ["x"]}, "unknown field"),
        ({**SCORE, "problems": ["d1", "d1"]}, "repeat"),
        ({**SCORE, "problems": ["heldout:1"]}, "not in the practice set"),
        ({**SCORE, "model": "all"}, "original"),
        ({**SCORE, "problems": []}, "non-empty"),
    ):
        with pytest.raises(BadRequest, match=pattern):
            validate_request(bad, DEV)
    many = [f"p{i}" for i in range(2049)]
    with pytest.raises(BadRequest, match="exceeds the limit of 2048"):
        validate_request({**SCORE, "problems": many}, set(many))


def test_the_logprob_form_keeps_a_score_summary_and_the_exact_form_empties_it(tmp_path):
    # Pins: a score summary is log-prob feedback: untouched by the 'logprob' form, stripped by the 'exact' form.
    class Store:
        def edited(self):
            return []

    summary = FakeService().run(validate_request(SCORE, DEV), Store(), str(tmp_path / "s"), 1)
    assert "paired_score" in summary and "mean_answer_logprob" in summary["original"]
    assert FeedbackPolicy("logprob").filter(summary) == summary
    exact = FeedbackPolicy("exact").filter(summary)
    assert "paired_score" not in exact and "mean_answer_logprob" not in exact["original"]


def test_only_dev_problem_ids_are_accepted():
    # Pins the data firewall at the request level: held-out, transfer or invented ids are refused.
    with pytest.raises(BadRequest, match="not in the practice set"):
        validate_request({**GEN, "problems": ["d1", "heldout:123"]}, DEV)


@pytest.mark.parametrize(
    "request_body,error_pattern",
    [
        (
            {**GEN, "model": "both", "problems": ["d1"] * 3, "n": 400},
            "exceeds the limit of 1024",
        ),  # both: 1,024 per model
        ({**GEN, "model": "original", "problems": ["d1"] * 3, "n": 800}, "exceeds the limit of 2048"),
        ({**GEN, "max_tokens": 9000}, "max_tokens"),
        ({**GEN, "n": 0}, "positive integer"),
        ({**GEN, "problems": []}, "non-empty"),
        ({**TF, "texts": []}, "non-empty"),
        ({**TF, "texts": ["x"] * 1025}, "exceeds the limit"),
        ({**TF, "model": "both"}, "original"),
        ({**TF, "return": {"topk": 51}}, "topk"),
        ({**TF, "return": {"hidden_states": [19]}}, "hidden_states"),
        ({**TF, "texts": ["a", "b", "c"], "return": {"attn_layers": [5]}}, "at most 2"),
        ({**TF, "return": {"attn_layers": [3]}}, "full-attention"),
        ({"type": "nope"}, "type"),
        ("not a dict", "type"),
    ],
)
def test_caps_and_malformed_requests_are_refused(request_body, error_pattern):
    # Pins the authors' caps (answers, tokens, texts, top-k, attention) and strict validation.
    with pytest.raises(BadRequest, match=error_pattern):
        validate_request(request_body, DEV)


def test_feedback_forms_filter_what_the_agent_sees(tmp_path):
    # Pins: 'exact' hides log-prob fields, 'logprob' hides accuracy fields, 'both' hides nothing.
    class Store:  # the fake service only needs the edit list
        def edited(self):
            return []

    fake_service = FakeService()
    teacher_forced_summary = fake_service.run(validate_request(TF, DEV), Store(), str(tmp_path / "a"), 1)
    generate_summary = fake_service.run(validate_request(GEN, DEV), Store(), str(tmp_path / "b"), 2)
    assert (
        "mean_token_logprob" in teacher_forced_summary
        and "accuracy" in generate_summary["original"]
        and "paired" in generate_summary
    )
    exact_tf, exact_gen = (
        FeedbackPolicy("exact").filter(teacher_forced_summary),
        FeedbackPolicy("exact").filter(generate_summary),
    )
    assert (
        "mean_token_logprob" not in exact_tf
        and "token_logprobs" not in exact_tf["files"]
        and "accuracy" in exact_gen["original"]
    )
    lp_tf, lp_gen = (
        FeedbackPolicy("logprob").filter(teacher_forced_summary),
        FeedbackPolicy("logprob").filter(generate_summary),
    )
    assert "mean_token_logprob" in lp_tf and "accuracy" not in lp_gen["original"] and "paired" not in lp_gen
    assert FeedbackPolicy("both").filter(teacher_forced_summary) == teacher_forced_summary


def test_the_exact_form_hides_every_log_prob_file_and_the_other_forms_keep_them():
    # Pins: under 'exact' the file list loses the top-k and score files (whose names are not summary keys) as well.
    files = {"input_ids": [2, 9], "topk_ids": [2, 8, 5], "topk_logprobs": [2, 8, 5], "score_original.jsonl": 2}
    summary = {"ok": True, "files": files}
    assert FeedbackPolicy("exact").filter(summary)["files"] == {"input_ids": [2, 9]}
    assert FeedbackPolicy("logprob").filter(summary)["files"] == files
    assert FeedbackPolicy("both").filter(summary)["files"] == files


def test_a_text_longer_than_the_cap_is_refused():
    # Pins: the per-text length cap.
    with pytest.raises(BadRequest, match="longer than"):
        validate_request({**TF, "texts": ["x" * 60_001]}, DEV)
    assert validate_request({**TF, "texts": ["x" * 60_000]}, DEV)


@pytest.mark.parametrize("invalid_model", ["nope", None, "Both", ""])
def test_the_generation_model_must_be_one_of_the_three(invalid_model):
    # Pins: "original", "edited" or "both" only.
    with pytest.raises(BadRequest, match="model"):
        validate_request({**GEN, "model": invalid_model}, DEV)
