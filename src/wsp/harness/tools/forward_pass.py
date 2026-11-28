"""`forward_pass`: run the model through the forward-pass service, charged against the budget when it returns."""

from __future__ import annotations

import json
import logging

from wsp.harness.profile import ModelProfile
from wsp.harness.service.hooks import describe
from wsp.harness.service.requests import BadRequest, FeedbackPolicy, validate_request
from wsp.harness.state.ledger import Refused
from wsp.harness.tools.base import Tool
from wsp.harness.tools.utils.hooks import attach_values_files
from wsp.harness.tools.utils.charging import CLOSING_NOTE, ChargedFailure, charged_call
from wsp.harness.tools.utils.texts import resolve_texts_file

from typing import TYPE_CHECKING
from wsp.types import Json

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from wsp.harness.context import RunContext


class ForwardPassTool(Tool):
    """Run the original and edited model on a request, within the pass budget."""

    name = "forward_pass"
    description = (
        "Run the model through the forward-pass tool (costs one unit of your budget when it returns; "
        "failed or identical requests are free). Request types: "
        "generate (model original|edited|both, problems = practice ids, n, max_tokens, activations), score "
        "(model original|edited|both, problems = practice ids: the log-probability of each correct answer digit on "
        "the evaluation prompt) and teacher_forced "
        "(model original|edited, texts = a list or a /work JSON file holding one, return) and kl (texts: how far "
        "your edit moves the next-token distributions from the original's)."
    )
    properties = {"request": {"type": "object"}}
    required = ("request",)

    def __init__(self, policy: FeedbackPolicy | None = None, hooks_profile: ModelProfile | None = None) -> None:
        """Args:
        policy: which parts of the result the agent may see; default: everything.
        hooks_profile: enables the `hooks` option of teacher-forced requests, described with this model's point names
            (default: hooks are refused)."""
        self.policy = policy or FeedbackPolicy("both")
        self.hooks_enabled = hooks_profile is not None
        self.hooks_description = describe(hooks_profile) if hooks_profile is not None else None  # for the prompt
        if self.hooks_description:
            self.description = f"{self.description} {self.hooks_description}"

    def run(self, context: RunContext, request: Json | None = None) -> str:  # type: ignore[override]  # keyword args per contract
        """Validate and run `request`."""
        try:
            validated = validate_request(
                resolve_texts_file(context, request),
                context.dev_ids,
                {**context.caps, "allow_hooks": self.hooks_enabled},
            )
            validated = attach_values_files(context, validated)
            if validated["type"] in ("score", "kl") and self.policy.form == "exact":
                raise BadRequest(f"{validated['type']} requests return log-probabilities, which this run does not give")
        except BadRequest as exception:
            context.refuse("bad_request", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        try:
            call = charged_call(
                context,
                kind="forward",
                prefix="fwd",
                request=validated,
                work=lambda call_index, out_dir: context.service.run(validated, context.store, out_dir, call_index),
                shown=self.policy.filter,
            )
        except Refused as exception:
            context.refuse("budget_or_identical", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        except ChargedFailure as failure:
            return f"The request failed and was NOT counted against your budget: {failure}"
        if context.closed_reason:
            logger.info("that was the last model call: the session is closed")
        result = {
            **self.policy.filter(call.summary),
            "pass": context.calls_used(),
            "files_dir": f"/work/fwd_{call.call_index}",
        }
        if context.closed_reason:
            result["session"] = CLOSING_NOTE
        return json.dumps(result, sort_keys=True)
