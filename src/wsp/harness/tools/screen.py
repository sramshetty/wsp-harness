"""`screen`: measure many candidate weight edits (sparse specs) in one call without saving any, or stack them."""

from __future__ import annotations

import json

from wsp.harness.service.requests import BadRequest, problem_ids
from wsp.harness.state import specs
from wsp.harness.state.ledger import Refused
from wsp.harness.tools.base import Tool
from wsp.harness.tools.utils.charging import CLOSING_NOTE, ChargedFailure, charged_call
from wsp.harness.tools.utils.texts import read_work_json

from typing import TYPE_CHECKING, Any
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

MAX_CANDIDATES = 2000
MAX_GREEDY_POOL = 100
MAX_GREEDY_STEPS = 30
MAX_ROWS = 2_000_000  # problems measured in one call, over all candidates (and greedy trials); about an hour


class ScreenTool(Tool):
    """Measure candidate edits on practice problems (teacher-forced), each applied only while it is measured."""

    name = "screen"
    section = "screen"
    description = (
        "Measure many candidate weight edits in one call without saving any. A candidate is "
        '{"name": str, "spec": [pieces]}; a piece is {"tensor": <model tensor name>, "rows" | "columns" | "entries": '
        '[ints], "factor": number} and sets those entries to ORIGINAL value x factor (0 deletes; entries are flat '
        "row-major positions; rows/columns need a 2-D tensor). Entries no piece names keep your current edit, so a "
        "candidate is measured on top of your current edit, and measuring or saving the same spec twice gives the same "
        "weights. Each candidate goes through the same guard as save_edit. Measures, on the evaluation prompt followed "
        "by the correct answer (teacher-forced), paired with your current edit: exact_points (change in the share of "
        "problems whose every answer digit is the top prediction, in points; a stand-in for exact match), "
        "answer_logprob (sum over the answer digits) and margin (gold digit over the best other token, clipped to "
        "+/-2), pooled and by operation, with standard errors. With greedy: {steps, max_group_loss}, the candidates "
        "form a pool and the tool adds, step by step, the one that gives the stack the best pooled exact_points, while "
        "it gains and no operation falls below -max_group_loss points; validate_on (ids) reports each step on other "
        "problems. Full results, and the greedy stack's spec, are in /work/screen_<k>/results.json. Save a spec with "
        "save_spec(spec) in python. This is a screen: confirm a saved edit with forward_pass generate 'both'. Every "
        "measure comes with its standard error: choose enough problems that it is small next to the effect you are "
        "looking for, and split a long candidate list across calls if it does not fit in one. "
        f"Limits: {MAX_CANDIDATES} candidates ({MAX_GREEDY_POOL} with greedy, {MAX_GREEDY_STEPS} steps); candidates x "
        f"problems (x steps with greedy) at most {MAX_ROWS:,}."
    )
    properties = {
        "candidates": {
            "description": 'a list of {"name", "spec"} objects, or the /work or /data path of a JSON file holding '
            "that list",
        },
        "problems": {"type": "array", "items": {"type": "string"}, "description": "practice ids to measure on"},
        "greedy": {
            "type": "object",
            "description": '{"steps": int, "max_group_loss": points}: stack the candidates greedily instead',
        },
        "validate_on": {
            "type": "array",
            "items": {"type": "string"},
            "description": "with greedy: practice ids on which each step is also reported (not used for choosing)",
        },
    }
    required = ("candidates", "problems")

    def run(  # type: ignore[override]  # keyword args per contract
        self,
        context: RunContext,
        candidates: Any = None,
        problems: Any = None,
        greedy: Any = None,
        validate_on: Any = None,
    ) -> str:
        """Validate the request, then measure it as one model call."""
        try:
            request = self.validate(context, candidates, problems, greedy, validate_on)
        except BadRequest as exception:
            context.refuse("bad_request", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        try:
            call = charged_call(
                context,
                kind="screen",
                prefix="screen",
                request=request,
                work=lambda _call_index, out_dir: context.service.screen(request, context.store, out_dir),
            )
        except Refused as exception:
            context.refuse("budget_or_identical", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        except ChargedFailure as failure:
            return f"The request failed and was NOT counted against your budget: {failure}"
        result = {
            **call.summary,
            "pass": context.calls_used(),
            "files_dir": f"/work/screen_{call.call_index}",
        }
        if context.closed_reason:
            result["session"] = CLOSING_NOTE
        return json.dumps(result, sort_keys=True)

    @staticmethod
    def validate(context: RunContext, candidates: Any, problems: Any, greedy: Any, validate_on: Any) -> Json:
        """The normalized request; raises BadRequest (free) for anything malformed or too large."""
        if isinstance(candidates, str):
            candidates = read_work_json(context, candidates, "candidates", data=True)
        limit = MAX_GREEDY_POOL if greedy is not None else MAX_CANDIDATES
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= limit:
            raise BadRequest(f'"candidates" must be a list of 1 to {limit} {{"name", "spec"}} objects')
        store = context.store
        names = set()
        for candidate in candidates:
            if not isinstance(candidate, dict) or set(candidate) != {"name", "spec"}:
                raise BadRequest('each candidate must be {"name": str, "spec": [pieces]}')
            if not isinstance(candidate["name"], str) or candidate["name"] in names:
                raise BadRequest(f"candidate names must be distinct strings ({candidate['name']!r})")
            names.add(candidate["name"])
            try:
                tensors = specs.flat_positions(candidate["spec"], store.base.shapes)
            except specs.SpecError as error:
                raise BadRequest(f"candidate {candidate['name']!r}: {error}") from None
            protected = sorted(set(tensors) & set(store.protected))
            if protected:
                raise BadRequest(f"candidate {candidate['name']!r}: {protected[0]} may not be edited")
        request: Json = {"type": "screen", "candidates": candidates}
        request["problems"] = distinct(problem_ids(problems, context.dev_ids), "problems")
        rows = len(candidates) * len(request["problems"])
        if greedy is not None:
            if not isinstance(greedy, dict) or set(greedy) != {"steps", "max_group_loss"}:
                raise BadRequest('"greedy" must be {"steps": int, "max_group_loss": number}')
            steps, loss = greedy["steps"], greedy["max_group_loss"]
            if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= MAX_GREEDY_STEPS:
                raise BadRequest(f'"steps" must be an integer from 1 to {MAX_GREEDY_STEPS}')
            if not specs.is_finite_number(loss) or loss < 0:
                raise BadRequest('"max_group_loss" must be a non-negative number of points')
            request["greedy"] = {"steps": steps, "max_group_loss": float(loss)}
            rows *= steps
            if validate_on is not None:
                request["validate_on"] = distinct(
                    problem_ids(validate_on, context.dev_ids, "validate_on"), "validate_on"
                )
                if set(request["validate_on"]) & set(request["problems"]):
                    raise BadRequest('"validate_on" must not share ids with "problems"')
                rows += steps * len(request["validate_on"])
        elif validate_on is not None:
            raise BadRequest('"validate_on" goes with "greedy"')
        if rows > MAX_ROWS:
            raise BadRequest(f"this call would measure {rows:,} problems; the limit is {MAX_ROWS:,}")
        return request


def distinct(ids: list[str], field: str) -> list[str]:
    """The ids, refused if any repeats (a repeat would weigh a problem twice in every mean)."""
    if len(set(ids)) != len(ids):
        raise BadRequest(f'"{field}" names a problem twice')
    return ids
