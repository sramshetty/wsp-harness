"""Charging for tools that run the model: one model-call unit per call, charged only when it returns.

Every tool that runs the model (`forward_pass`, the interpretation tools' `features` and `fidelity` actions) goes
through `charged_call`, so they share the same rules: an identical request with unchanged edits, and any request after
the budget is spent, are refused for free (`Refused`); a call that fails costs nothing (`ChargedFailure`); the request
and its result are saved under `requests/`; and one audit record is written. Lookups that do not run the model
skip it."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass

from typing import TYPE_CHECKING
from collections.abc import Callable
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

logger = logging.getLogger(__name__)

CLOSING_NOTE = (
    "This was your last model call. The session is now closed and every tool is refused. Reply without a tool "
    "call, with your final choice and report; the edits that edited() reports are submitted."
)


class ChargedFailure(RuntimeError):
    """The model call failed after it was reserved; nothing was charged. The message is what the agent sees."""


@dataclass
class ChargedCall:
    """A committed model call."""

    summary: Json  # what the work returned, as saved in requests/<prefix>_<k>.done.json
    call_index: int  # the call's number among the run's charged calls
    seconds: float
    out_dir: str  # where the work wrote its files (the run's /work/<prefix>_<k>)


def charged_call(
    context: RunContext,
    *,
    kind: str,
    prefix: str,
    request: Json,
    work: Callable[[int, str], Json],
    shown: Callable[[Json], Json] | None = None,
) -> ChargedCall:
    """Reserve one model call, run `work`, and commit the charge when it returns.

    Args:
        context: the RunContext (ledger, edit store, logs).
        kind: the audit record kind, for example "forward".
        prefix: file prefix under requests/ and work/, for example "fwd".
        request: the validated request; it is hashed with the edit state to refuse identical repeats.
        work: `work(call_index, out_dir) -> summary`; it runs the model and may write files into out_dir.
        shown: what the agent is shown of the summary, for the audit record (default: all of it).

    Returns:
        The committed call.

    Raises:
        Refused: the budget is spent or the request repeats an earlier one (free).
        ChargedFailure: `work` raised; the reservation was released and nothing was charged.
    """
    request_hash = context.ledger.reserve(request, context.store.state_hash())
    call_index = context.ledger.used + 1
    out_dir = os.path.join(context.dir, "work", f"{prefix}_{call_index}")
    json.dump(
        {"k": call_index, "request": request, "edit_hash": context.store.state_hash()},
        open(os.path.join(context.dir, "requests", f"{prefix}_{call_index}.json"), "w"),
        indent=1,
    )
    start_time = time.time()
    try:
        summary = work(call_index, out_dir)
    except Exception as exception:  # a failed request is free
        logger.error("%s request %d failed (not charged): %r", kind, call_index, exception, exc_info=True)
        context.ledger.fail(request_hash)
        context.record_audit(kind, k=call_index, status="failed", error=repr(exception))
        context.save_state()
        raise ChargedFailure(str(exception)) from exception
    context.ledger.commit(request_hash, {"edit_hash": context.store.state_hash()})
    json.dump(summary, open(os.path.join(context.dir, "requests", f"{prefix}_{call_index}.done.json"), "w"), indent=1)
    seconds = round(time.time() - start_time, 3)
    context.record_audit(
        kind,
        k=call_index,
        status="ok",
        request=request,
        shown=shown(summary) if shown else summary,
        s=seconds,
        passes=context.ledger.used,
        edit_hash=context.store.state_hash(),
    )
    context.save_state()
    logger.info("%s call %d/%d ok in %.1fs", kind, context.ledger.used, context.state["budget"], seconds)
    return ChargedCall(summary, call_index, seconds, out_dir)
