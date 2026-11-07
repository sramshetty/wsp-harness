"""`forward_pass`: run the model through the forward-pass service, charged against the budget when it returns."""

from __future__ import annotations

import json
import os
import time

from wsp.harness.service.requests import BadRequest, FeedbackPolicy, validate_request
from wsp.harness.state.ledger import Refused
from wsp.harness.tools.base import Tool

from typing import TYPE_CHECKING
from wsp.types import Json

CLOSING_NOTE = (
    "This was your last model call. The session is now closed and every tool is refused. Reply without a tool "
    "call, with your final choice and report; the edits that edited() reports are submitted."
)

if TYPE_CHECKING:
    from wsp.harness.context import RunContext


class ForwardPassTool(Tool):
    """Run the original and edited model on a request, within the pass budget."""

    name = "forward_pass"
    description = (
        "Run the model through the forward-pass tool (costs one unit of your budget when it returns; "
        "failed or identical requests are free). Request types: "
        "generate (model original|edited|both, problems = practice ids, n, max_tokens, activations) and teacher_forced "
        "(model original|edited, texts, return)."
    )
    properties = {"request": {"type": "object"}}
    required = ("request",)

    def __init__(self, policy: FeedbackPolicy | None = None) -> None:
        """Args:
        policy: which parts of the result the agent may see; default: everything."""
        self.policy = policy or FeedbackPolicy("both")

    def run(self, context: RunContext, request: Json | None = None) -> str:  # type: ignore[override]  # keyword args per contract
        """Validate and run `request`."""
        try:
            validated = validate_request(request, context.dev_ids, context.caps)
        except BadRequest as exception:
            context.refuse("bad_request", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        try:
            request_hash = context.ledger.reserve(validated, context.store.state_hash())
        except Refused as exception:
            context.refuse("budget_or_identical", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        call_index = context.ledger.used + 1
        out_dir = os.path.join(context.dir, "work", f"fwd_{call_index}")
        json.dump(
            {"k": call_index, "request": validated, "edit_hash": context.store.state_hash()},
            open(os.path.join(context.dir, "requests", f"fwd_{call_index}.json"), "w"),
            indent=1,
        )
        start_time = time.time()
        try:
            summary = context.service.run(validated, context.store, out_dir, call_index)
        except Exception as exception:  # a failed request is free
            context.ledger.fail(request_hash)
            context.log("forward", k=call_index, status="failed", error=repr(exception))
            context.save_state()
            return f"The request failed and was NOT counted against your budget: {exception}"
        shown = self.policy.filter(summary)
        context.ledger.commit(request_hash, {"edit_hash": context.store.state_hash()})
        json.dump(summary, open(os.path.join(context.dir, "requests", f"fwd_{call_index}.done.json"), "w"), indent=1)
        context.log(
            "forward",
            k=call_index,
            status="ok",
            request=validated,
            shown=shown,
            s=round(time.time() - start_time, 3),
            passes=context.ledger.used,
            edit_hash=context.store.state_hash(),
        )
        context.save_state()
        result = {
            **shown,
            "pass": f"{context.ledger.used}/{context.state['budget']}",
            "files_dir": f"/work/fwd_{call_index}",
        }
        if context.closed_reason:
            result["session"] = CLOSING_NOTE
        return json.dumps(result, sort_keys=True)
