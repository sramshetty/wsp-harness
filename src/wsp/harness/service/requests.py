"""The forward-pass service interface: strict request validation (the authors' two request types and caps, plus our
prompt-probing policy: free-text probing only for log-prob and activation passes) and a feedback-form filter.

Level 2 is enforced by the schema: `generate` takes dev item ids and no prompt field, so generation always uses the
fixed evaluation prompts; `teacher_forced` takes arbitrary raw texts. `score` (ours) takes dev item ids and returns the
log-probability of each correct answer digit on the evaluation prompt, computed as the evaluator computes it. Unknown
fields are refused, never ignored."""

from __future__ import annotations

from typing import Any, Protocol

from wsp.types import Json

CAPS = {
    "answers": 2048,
    "answers_both_per_model": 1024,
    "max_tokens": 8192,
    "texts": 1024,
    "max_chars_per_text": 60_000,
    "topk": 50,
    "attn_max_texts": 2,
    "full_attention_layers": (5, 11, 17),
    "n_layers": 18,
}
GEN_KEYS = {"type", "model", "problems", "n", "max_tokens", "activations"}
SCORE_KEYS = {"type", "model", "problems"}
TF_KEYS = {"type", "model", "texts", "return"}
KL_KEYS = {"type", "texts"}
HOOK_REQUEST_KEYS = {"hooks", "positions"}  # accepted only when the run enables hooks (caps["allow_hooks"])
RETURN_KEYS = {"token_logprobs", "topk", "hidden_states", "mlp_act", "attn_layers"}


class BadRequest(ValueError):
    """A malformed or out-of-policy request: refused for free; the message is what the agent sees."""


class ForwardPassService(Protocol):
    """What a run needs from a forward-pass service (the real GPU one, or a fake in tests)."""

    def run(self, request: Json, store: Any, out_dir: str, call_index: int) -> Json:
        """Run one validated request against the edit store's current state and return its summary."""
        ...

    device: str

    def capture(
        self, which: str, texts: list[str], layers: list[int], sites: list[str], store: Any
    ) -> tuple[list[list[int]], dict[tuple[str, int], list[Any]]]:
        """Token ids of each text and its activations at (site, layer), from the original or the edited model."""
        ...

    def unembedding(self) -> Any:
        """The token embedding matrix [vocab, d_model] as float32."""
        ...

    def decode_tokens(self, token_ids: list[int]) -> list[str]:
        """The text of each token id."""
        ...

    def attribute(self, request: Json, store: Any, out_dir: str) -> Json:
        """First-order estimates of deleting single MLP weights; results are written under out_dir."""
        ...

    def screen(self, request: Json, store: Any, out_dir: str) -> Json:
        """Measure candidate edits (sparse specs) without saving them; results are written under out_dir."""
        ...


def _ints(values: Any, lowest: int, highest: int, field_name: str) -> list[int]:
    if not isinstance(values, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) and lowest <= i <= highest for i in values
    ):
        raise BadRequest(f"{field_name} must be a list of integers in [{lowest}, {highest}]")
    return values


def problem_ids(probs: Any, dev_ids: set[str], field: str = "problems") -> list[str]:
    """`probs` as a list of practice ids (the request's `field`); raises BadRequest unless every id is one the agent
    may use."""
    if not isinstance(probs, list) or not probs or not all(isinstance(problem_id, str) for problem_id in probs):
        raise BadRequest(f'"{field}" must be a non-empty list of dev item ids')
    unknown = [problem_id for problem_id in probs if problem_id not in dev_ids]
    if unknown:
        raise BadRequest(
            f"{len(unknown)} problem id(s) are not in the practice set you may use (first: {unknown[0]!r})"
        )
    return probs


def checked_texts(request: Json, caps: Json) -> list[str]:
    """The request's texts: a non-empty list of non-empty strings within the count and length caps."""
    texts = request.get("texts")
    if not isinstance(texts, list) or not texts or not all(isinstance(text, str) and text for text in texts):
        raise BadRequest('"texts" must be a non-empty list of non-empty strings')
    if len(texts) > caps["texts"]:
        raise BadRequest(f"{len(texts)} texts exceeds the limit of {caps['texts']}")
    if any(len(text) > caps["max_chars_per_text"] for text in texts):
        raise BadRequest(f"a text is longer than {caps['max_chars_per_text']} characters")
    return texts


def validate_request(request: Any, dev_ids: set[str], caps: Json = CAPS) -> Json:
    """Return the normalized request (defaults filled in) or raise BadRequest.

    Args:
        request: the agent's raw request.
        dev_ids: ids of the problems the agent may reference.
        caps: size limits.
    """
    if not isinstance(request, dict) or request.get("type") not in ("generate", "teacher_forced", "score", "kl"):
        raise BadRequest('the request must be an object with "type": "generate", "teacher_forced", "score" or "kl"')
    request_type = request["type"]
    hook_keys = HOOK_REQUEST_KEYS if caps.get("allow_hooks") else set()
    allowed_keys = (
        GEN_KEYS | hook_keys
        if request_type == "generate"
        else SCORE_KEYS
        if request_type == "score"
        else KL_KEYS
        if request_type == "kl"
        else TF_KEYS | hook_keys
    )
    extra = set(request) - allowed_keys
    if extra:
        raise BadRequest(
            f"unknown field(s) for {request_type}: {sorted(extra)}"
            + (
                "; generation always uses the fixed evaluation prompts (no prompt field); use teacher_forced to probe "
                "your own texts"
                if request_type == "generate"
                else ""
            )
        )
    if request_type == "score":
        if request.get("model") not in ("original", "edited", "both"):
            raise BadRequest('"model" must be "original", "edited" or "both"')
        probs = problem_ids(request.get("problems"), dev_ids)
        if len(set(probs)) != len(probs):
            raise BadRequest('"problems" must not repeat an id')
        if len(probs) > caps["answers"]:
            raise BadRequest(f"{len(probs)} problems exceeds the limit of {caps['answers']}")
        return {"type": "score", "model": request["model"], "problems": probs}
    if request_type == "generate":
        if request.get("model") not in ("original", "edited", "both"):
            raise BadRequest('"model" must be "original", "edited" or "both"')
        probs, n_samples = problem_ids(request.get("problems"), dev_ids), request.get("n")
        if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1:
            raise BadRequest('"n" (samples per problem) must be a positive integer')
        max_tokens = request.get("max_tokens", caps["max_tokens"])
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= caps["max_tokens"]:
            raise BadRequest(f'"max_tokens" must be an integer in [1, {caps["max_tokens"]}]')
        per_model = len(probs) * n_samples
        answer_cap = caps["answers_both_per_model"] if request["model"] == "both" else caps["answers"]
        if per_model > answer_cap:
            raise BadRequest(
                f"{per_model} answers per model exceeds the limit of {answer_cap}"
                + (" (both: per model)" if request["model"] == "both" else "")
            )
        activations = request.get("activations")
        if activations is not None:
            if not isinstance(activations, dict) or set(activations) - {"layers", "mlp"}:
                raise BadRequest('"activations" must be {"layers": [...], "mlp": true|false}')
            _ints(activations.get("layers", []), 0, caps["n_layers"], '"activations.layers"')
        generate: Json = {
            "type": "generate",
            "model": request["model"],
            "problems": probs,
            "n": n_samples,
            "max_tokens": max_tokens,
            "activations": activations,
        }
        if "hooks" in request or "positions" in request:
            from wsp.harness.service.hooks import validate_generation_hooks

            generate.update(validate_generation_hooks(request.get("hooks"), request.get("positions")))
        return generate
    if request_type == "kl":
        return {"type": "kl", "texts": checked_texts(request, caps)}
    # teacher_forced
    if request.get("model") not in ("original", "edited"):
        raise BadRequest('"model" must be "original" or "edited"')
    texts = checked_texts(request, caps)
    returns = request.get("return", {})
    if not isinstance(returns, dict) or set(returns) - RETURN_KEYS:
        raise BadRequest(f'"return" keys must be among {sorted(RETURN_KEYS)}')
    if "topk" in returns and not (isinstance(returns["topk"], int) and 1 <= returns["topk"] <= caps["topk"]):
        raise BadRequest(f'"topk" must be an integer in [1, {caps["topk"]}]')
    for k, highest in (("hidden_states", caps["n_layers"]), ("mlp_act", caps["n_layers"] - 1)):
        if k in returns:
            _ints(returns[k], 0, highest, f'"{k}"')
    if returns.get("attn_layers"):
        if len(texts) > caps["attn_max_texts"]:
            raise BadRequest(f'"attn_layers" works for at most {caps["attn_max_texts"]} texts')
        if set(_ints(returns["attn_layers"], 0, caps["n_layers"], '"attn_layers"')) - set(
            caps["full_attention_layers"]
        ):
            raise BadRequest(f'"attn_layers" must be full-attention layers {list(caps["full_attention_layers"])}')
    normalized: Json = {"type": "teacher_forced", "model": request["model"], "texts": texts, "return": returns}
    if "hooks" in request or "positions" in request:
        from wsp.harness.service.hooks import validate_hooks

        normalized.update(validate_hooks(request.get("hooks"), request.get("positions")))
    return normalized


class FeedbackPolicy:
    """Which form of output feedback the agent receives (exact match only, log-prob only, or both), enforced by
    filtering the service's summary, not by the prompt."""

    LOGPROB_KEYS = {
        "mean_token_logprob",
        "topk",
        "token_logprobs",
        "mean_answer_logprob",
        "all_digits_top1",
        "answer_logprob_difference",
        "all_digits_top1_difference",
        "problems_better",
        "problems_worse",
        "paired_score",
        "logprob_standard_error",
        "all_digits_top1_change",
    }
    EXACT_KEYS = {
        "accuracy",
        "accuracy_by_source",
        "failures",
        "paired",
        "mean_tokens",
        "cut_share",
        "accuracy_difference",
        "standard_error",
        "original_accuracy",
    }

    def __init__(self, form: str = "both") -> None:
        assert form in ("both", "exact", "logprob")
        self.form = form

    def _drop(self, value: Any, keys: set[str]) -> Any:
        if isinstance(value, dict):
            return {k: self._drop(v, keys) for k, v in value.items() if k not in keys}
        return value

    def filter(self, summary: Json) -> Json:
        """Keep only the parts of `summary` this feedback form allows."""
        if self.form == "both":
            return summary
        filtered = self._drop(summary, self.LOGPROB_KEYS if self.form == "exact" else self.EXACT_KEYS)
        if "files" in filtered and isinstance(filtered["files"], dict):
            drop = ("token_logprobs", "topk", "score") if self.form == "exact" else ()
            filtered["files"] = (
                {k: v for k, v in filtered["files"].items() if not k.startswith(drop)} if drop else filtered["files"]
            )
        return filtered
