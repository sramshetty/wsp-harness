"""`forward_pass`: run the model through the forward-pass service, charged against the budget when it returns."""

from __future__ import annotations

import json
import logging
import os
import time

from wsp.harness.service.requests import BadRequest, FeedbackPolicy, validate_request
from wsp.harness.state.ledger import Refused
from wsp.harness.tools.base import Tool

from typing import TYPE_CHECKING
from wsp.types import Json

logger = logging.getLogger(__name__)

MAX_TEXTS_FILE_BYTES = 20_000_000

CLOSING_NOTE = (
    "This was your last model call. The session is now closed and every tool is refused. Reply without a tool "
    "call, with your final choice and report; the edits that edited() reports are submitted."
)

if TYPE_CHECKING:
    from wsp.harness.context import RunContext


def resolve_texts_file(context: RunContext, request: Json | None) -> Json | None:
    """If `texts` is a path under /work, return the request with the file's contents (a JSON list of strings) instead.

    The sandbox writes /work, so the path is untrusted: it must stay inside the run's work folder after symlinks are
    resolved, name a regular file under a size cap, and no file content is ever echoed back in an error.

    Args:
        context: the RunContext (its folder holds the host side of /work).
        request: the agent's request.

    Returns:
        The request unchanged, or a copy with `texts` replaced by the file's list.

    Raises:
        BadRequest: the path is outside /work, missing, too large or not a JSON file.
    """
    if not isinstance(request, dict) or not isinstance(request.get("texts"), str):
        return request
    path = request["texts"]
    if not path.startswith("/work/"):
        raise BadRequest('"texts" given as a path must be a file under /work/')
    work = os.path.realpath(os.path.join(context.dir, "work"))
    real = os.path.realpath(os.path.join(work, path[len("/work/") :]))
    if not real.startswith(work + os.sep) or not os.path.isfile(real):
        raise BadRequest(f'"texts" file {path} does not exist under /work')
    if os.path.getsize(real) > MAX_TEXTS_FILE_BYTES:
        raise BadRequest(f'"texts" file {path} is larger than {MAX_TEXTS_FILE_BYTES // 1_000_000} MB')
    try:
        texts = json.load(open(real))
    except ValueError:
        raise BadRequest(f'"texts" file {path} is not valid JSON (it must hold a list of strings)') from None
    return {**request, "texts": texts}


class ForwardPassTool(Tool):
    """Run the original and edited model on a request, within the pass budget."""

    name = "forward_pass"
    description = (
        "Run the model through the forward-pass tool (costs one unit of your budget when it returns; "
        "failed or identical requests are free). Request types: "
        "generate (model original|edited|both, problems = practice ids, n, max_tokens, activations) and teacher_forced "
        "(model original|edited, texts = a list or a /work JSON file holding one, return)."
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
            validated = validate_request(resolve_texts_file(context, request), context.dev_ids, context.caps)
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
            logger.error("forward request %d failed (not charged): %r", call_index, exception, exc_info=True)
            context.ledger.fail(request_hash)
            context.record_audit("forward", k=call_index, status="failed", error=repr(exception))
            context.save_state()
            return f"The request failed and was NOT counted against your budget: {exception}"
        shown = self.policy.filter(summary)
        context.ledger.commit(request_hash, {"edit_hash": context.store.state_hash()})
        json.dump(summary, open(os.path.join(context.dir, "requests", f"fwd_{call_index}.done.json"), "w"), indent=1)
        context.record_audit(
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
        logger.info(
            "forward pass %d/%d (%s) ok in %.1fs",
            context.ledger.used,
            context.state["budget"],
            validated["type"],
            time.time() - start_time,
        )
        if context.closed_reason:
            logger.info("that was the last model call: the session is closed")
        result = {
            **shown,
            "pass": f"{context.ledger.used}/{context.state['budget']}",
            "files_dir": f"/work/fwd_{call_index}",
        }
        if context.closed_reason:
            result["session"] = CLOSING_NOTE
        return json.dumps(result, sort_keys=True)
