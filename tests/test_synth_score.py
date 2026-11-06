"""Tests for wsp.synth.score. Each test says what it pins."""

import pytest
import torch

from wsp.synth import score as synth_score

ITEM = {"id": "x", "op": "add", "a": 41, "b": 82, "answer": "123", "question": "41 + 82 ="}


# ---- exact-match grading ----


@pytest.mark.parametrize(
    "text,strict,lenient",
    [
        ("123", 1, 1),
        ("  123\n", 1, 1),
        ("123.", 1, 1),  # the bare number, with harmless decoration
        ("1,230", 0, 0),  # a different number with a comma
        ("The answer is 123.", 0, 1),  # right number, wrong format: only lenient
        ("41 + 82 = 123", 0, 1),  # echoes the question: lenient uses the last integer
        ("123 because 41 + 82", 0, 0),  # the last integer is an operand
        ("", 0, 0),
        ("I don't know", 0, 0),
        ("124", 0, 0),
    ],
)
def test_grade_instruction_mode(text, strict, lenient):
    # Pins instruction mode: strict needs the number alone, lenient takes the last integer, wrong numbers never pass.
    graded = synth_score.grade(ITEM, text, "instruction")
    assert (graded["exact_strict"], graded["exact_lenient"]) == (strict, lenient)


@pytest.mark.parametrize(
    "text,strict,lenient",
    [
        ("123\n", 1, 1),
        (" 123.", 1, 1),
        ("123\n\n41 + 82 = 123", 1, 1),  # the first number is the answer; what follows is ignored
        ("123 apples, 41 + 82", 1, 0),  # first number right, last integer is an operand
        ("1234", 0, 0),  # the full number must match, not a prefix
        ("124\nSo 41 + 82 = 123", 0, 1),  # first number wrong but the last one right
        ("", 0, 0),
        ("no number", 0, 0),
    ],
)
def test_grade_prefill_mode(text, strict, lenient):
    # Pins: prefill mode (the default): strict = the FIRST number of the reply equals the answer, whatever follows.
    graded = synth_score.grade(ITEM, text)
    assert (graded["exact_strict"], graded["exact_lenient"]) == (strict, lenient)


def test_grade_accepts_thousands_commas_for_large_answers():
    # Pins: "1,234" is the number 1234.
    item = {"answer": "1234"}
    assert (
        synth_score.grade(item, "1,234")["exact_strict"] == 1
        and synth_score.grade(item, "1,234", "instruction")["exact_strict"] == 1
    )


@pytest.mark.parametrize(
    "text,strict,lenient",
    [
        ("So 41 + 82 = 123. \\boxed{123}", 1, 1),
        ("... \\boxed{1,23}", 1, 1),
        ("\\boxed{ 123 }.", 1, 1),  # commas / spaces ignored
        ("first \\boxed{5} then \\boxed{123}", 1, 1),  # the LAST box counts
        ("\\boxed{124}. Check: 41 + 82 = 123", 0, 1),  # wrong box, last integer right
        ("The answer is 123.", 0, 1),
        ("\\boxed{123} and then 5", 1, 0),
        ("no number", 0, 0),
        ("\\boxed{12", 0, 0),  # an unclosed box (a cut-off answer) is not an answer
    ],
)
def test_grade_natural_mode(text, strict, lenient):
    # Pins: natural mode (T1b): strict = the LAST \\boxed{} content equals the answer; lenient = the last integer does.
    graded = synth_score.grade(ITEM, text, "natural")
    assert (graded["exact_strict"], graded["exact_lenient"]) == (strict, lenient)


def test_natural_mode_has_no_teacher_forced_channel():
    # Pins: asking for log-probs in natural mode is an error, not a silent wrong number.
    with pytest.raises(ValueError):
        synth_score.teacher_forced(FakeModel(), FakeTok(), [ITEM], mode="natural", log=lambda *_: None)


# ---- per-digit carry flags ----


def test_digit_flags_addition_with_a_chain_of_carries():
    # Pins: 999 + 1 = 1000 has places 0..3 (ones first); carries arrive at places 1 to 3; most significant digit first.
    assert synth_score.digit_flags("add", 999, 1) == [(3, 1), (2, 1), (1, 1), (0, 0)]


def test_digit_flags_subtraction_with_a_chain_of_borrows():
    # Pins: 1000 - 1 = 999. A borrow arrives at places 1 and 2, none at the ones place.
    assert synth_score.digit_flags("sub", 1000, 1) == [(2, 1), (1, 1), (0, 0)]


def test_digit_flags_without_carries_and_for_multiplication():
    # Pins: no carry anywhere gives all zeros; multiplication has no per-digit carry flag (None).
    assert [carry for _, carry in synth_score.digit_flags("add", 123, 456)] == [0, 0, 0]
    assert [carry for _, carry in synth_score.digit_flags("mul", 12, 3)] == [None, None]


# ---- teacher-forced alignment (a fake model: the classic off-by-one bug is checked here) ----


class FakeTok:
    """Character-level tokenizer: digits 0-9 -> ids 0-9, <end_of_turn> -> 10, pad 11, everything else 12-30, <bos>
    31."""

    pad_token_id = 11

    def convert_tokens_to_ids(self, token_text):
        return (
            [self.convert_tokens_to_ids(token) for token in token_text]
            if isinstance(token_text, list)
            else (10 if token_text == "<end_of_turn>" else int(token_text))
        )

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "<bos>U:" + messages[0]["content"] + "\nM:"

    def __call__(self, text, add_special_tokens=True):
        token_ids = []
        while text:
            if text.startswith("<bos>"):
                token_ids.append(31)
                text = text[5:]
            else:
                char, text = text[0], text[1:]
                token_ids.append(int(char) if char.isdigit() else 12 + ord(char) % 19)
        return {"input_ids": ([31] if add_special_tokens else []) + token_ids}


class FakeModel:
    """A next-token oracle: puts all mass on the true next token, except `corrupt` maps a true next token to another."""

    device = "cpu"

    def __init__(self, corrupt=None):
        self.corrupt = corrupt or {}

    def __call__(self, input_ids, attention_mask):
        batch_size, seq_len = input_ids.shape
        logits = torch.zeros(batch_size, seq_len, 32)
        for batch_index in range(batch_size):
            for position in range(seq_len - 1):
                next_token = input_ids[batch_index, position + 1].item()
                logits[batch_index, position, self.corrupt.get(next_token, next_token)] = 30.0
        return type("Out", (), {"logits": logits})()


def test_teacher_forced_oracle_scores_zero_and_is_exact():
    # Pins: instruction mode with an oracle: every digit and the end-of-turn token have log-prob ~0 and are top-1.
    item = {**ITEM, "answer": "123"}
    result = synth_score.teacher_forced(FakeModel(), FakeTok(), [item], mode="instruction", log=lambda *_: None)[0]
    assert len(result["digit_logprobs"]) == 3 and all(abs(logprob) < 1e-6 for logprob in result["digit_logprobs"])
    assert result["tf_exact"] and result["top1_eot"] and abs(result["eot_logprob"]) < 1e-6


def test_teacher_forced_attributes_an_error_to_the_right_digit():
    # Pins alignment: only the wrong third digit of 1234 is flagged, with a very negative log-prob; tf_exact is False.
    item = {"id": "y", "op": "add", "a": 1000, "b": 234, "answer": "1234", "question": "1000 + 234 ="}
    result = synth_score.teacher_forced(
        FakeModel(corrupt={3: 4}), FakeTok(), [item], mode="instruction", log=lambda *_: None
    )[0]
    assert result["top1_digits"] == [True, True, False, True]
    assert result["digit_logprobs"][2] < -20 and all(
        abs(result["digit_logprobs"][digit_index]) < 1e-6 for digit_index in (0, 1, 3)
    )
    assert not result["tf_exact"] and abs(result["answer_logprob"] - result["digit_logprobs"][2]) < 1e-6


def test_teacher_forced_is_independent_of_batching_and_order():
    # Pins: padding and batch composition do not change an item's scores; records come back in item order.
    items = [
        {**ITEM, "id": f"i{number}", "a": number, "b": 1, "answer": str(number + 1), "question": f"{number} + 1 ="}
        for number in (5, 50, 500, 7)
    ]
    results_batch_1 = synth_score.teacher_forced(FakeModel(), FakeTok(), items, batch_size=1, log=lambda *_: None)
    # default (prefill) mode
    many = synth_score.teacher_forced(FakeModel(), FakeTok(), items, batch_size=4, log=lambda *_: None)
    assert [result["id"] for result in many] == [i["id"] for i in items]
    for result_batch_1, result_batch_many in zip(results_batch_1, many):
        assert (
            result_batch_1["digit_logprobs"] == pytest.approx(result_batch_many["digit_logprobs"])
            and result_batch_1["top1_digits"] == result_batch_many["top1_digits"]
        )


def test_prefill_mode_scores_digits_only_and_attributes_errors_correctly():
    # Pins: prefill has no end-of-turn target; tf_exact means every digit is top-1; a wrong digit blames its place.
    item = {"id": "y", "op": "add", "a": 1000, "b": 234, "answer": "1234", "question": "1000 + 234 =", "flipped": False}
    correct_result = synth_score.teacher_forced(FakeModel(), FakeTok(), [item], log=lambda *_: None)[0]
    assert (
        correct_result["tf_exact"]
        and correct_result["eot_logprob"] is None
        and correct_result["top1_eot"] is None
        and len(correct_result["digit_logprobs"]) == 4
    )
    corrupt_result = synth_score.teacher_forced(FakeModel(corrupt={2: 7}), FakeTok(), [item], log=lambda *_: None)[0]
    assert corrupt_result["top1_digits"] == [True, False, True, True] and not corrupt_result["tf_exact"]


def test_places_and_carry_flags_line_up_with_the_digit_scores():
    # Pins: each record's places / carry_in have one entry per answer digit, most significant first.
    item = {"id": "z", "op": "add", "a": 999, "b": 1, "answer": "1000", "question": "999 + 1 ="}
    result = synth_score.teacher_forced(FakeModel(), FakeTok(), [item], log=lambda *_: None)[0]
    assert (
        result["places"] == [3, 2, 1, 0] and result["carry_in"] == [1, 1, 1, 0] and len(result["digit_logprobs"]) == 4
    )


# ---- the real tokenizer (skipped if the model is not in the local cache) ----


@pytest.fixture(scope="module")
def real_tok():
    try:
        from wsp import model

        return model.load_tokenizer()
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"Gemma tokenizer not available: {error}")


def test_gemma_digits_are_single_tokens_and_joint_tokenization_matches(real_tok):
    # Pins the assumption scoring relies on: one token per digit, and prompt+answer tokenizes as prompt then answer.
    for answer in ("8", "133", "100000"):
        assert len(real_tok(answer, add_special_tokens=False)["input_ids"]) == len(answer)
    prompt = synth_score.render(real_tok, ITEM)
    joint = real_tok(prompt + "123", add_special_tokens=False)["input_ids"]
    separator = (
        real_tok(prompt, add_special_tokens=False)["input_ids"] + real_tok("123", add_special_tokens=False)["input_ids"]
    )
    assert joint == separator
    assert real_tok.convert_tokens_to_ids("<end_of_turn>") == 106


def test_rendered_prompt_shape(real_tok):
    # Pins both prompt modes: the template, then the instruction (instruction) or the equation as the reply (prefill).
    assert synth_score.render(real_tok, ITEM, "instruction") == (
        "<bos><start_of_turn>user\n41 + 82 =\nAnswer with just the number.<end_of_turn>\n<start_of_turn>model\n"
    )
    assert (
        synth_score.render(real_tok, ITEM)
        == "<bos><start_of_turn>user\n41 + 82 =<end_of_turn>\n<start_of_turn>model\n41 + 82 = "
    )


def test_natural_prompt_is_the_math500_prompt(real_tok):
    # Pins the natural mode: the question plus the MATH-500 instruction, nothing prefilled.
    assert synth_score.render(real_tok, ITEM, "natural") == (
        "<bos><start_of_turn>user\n41 + 82 =\nPlease reason step by step, and put your final "
        "answer within \\boxed{}.<end_of_turn>\n<start_of_turn>model\n"
    )


def test_equation_prefix_follows_the_displayed_order():
    # Pins: the prefilled equation uses the operands in the order the question displays them (flipped items included).
    assert synth_score.equation_prefix({"op": "mul", "a": 12, "b": 3, "flipped": False}) == "12 \u00d7 3 = "
    assert synth_score.equation_prefix({"op": "mul", "a": 12, "b": 3, "flipped": True}) == "3 \u00d7 12 = "
    assert synth_score.equation_prefix({"op": "sub", "a": 90, "b": 4}) == "90 - 4 = "


def test_prefill_prompt_tokenizes_jointly_like_separately_on_real_items(real_tok):
    # Pins: for prefill prompts (ending in a lone space token), tokenizing prompt + answer jointly equals apart.
    from wsp.synth import gen as synth_gen

    splits, _ = synth_gen.build_splits(0, {"dev": 4})
    for item in splits["dev"][::7]:
        prompt = synth_score.render(real_tok, item)
        joint = real_tok(prompt + item["answer"], add_special_tokens=False)["input_ids"]
        separator = (
            real_tok(prompt, add_special_tokens=False)["input_ids"]
            + real_tok(item["answer"], add_special_tokens=False)["input_ids"]
        )
        assert joint == separator, (item["id"], item["question"])
        assert real_tok.convert_ids_to_tokens(real_tok(prompt, add_special_tokens=False)["input_ids"][-1]) == "\u2581"
