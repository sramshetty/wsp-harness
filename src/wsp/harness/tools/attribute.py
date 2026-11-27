"""`attribute`: first-order estimates of deleting single MLP weights, from activation gradients in the service."""

from __future__ import annotations

import json
import re

from wsp.harness.service.requests import BadRequest, problem_ids
from wsp.harness.state.ledger import Refused
from wsp.harness.tools.base import Tool
from wsp.harness.tools.screen import distinct
from wsp.harness.tools.utils.charging import CLOSING_NOTE, ChargedFailure, charged_call

from typing import TYPE_CHECKING, Any
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

MAX_PROBLEMS = 3000
MAX_TOP = 4096
MLP_WEIGHT = re.compile(r"model\.layers\.\d+\.mlp\.(gate|up|down)_proj\.weight")
NEURON = re.compile(r"L(\d+)\.(\d+)")


class AttributeTool(Tool):
    """Rank single MLP weights by the predicted effect of deleting them."""

    name = "attribute"
    section = "screen"
    description = (
        "Rank single MLP weights by a first-order estimate of what deleting each would do, computed in the service "
        "with activation gradients (no weight is changed or trained). The objective is the correct answer digit's "
        "margin over the best other token, clipped to +/-2, averaged over the answer digits of each operation in "
        "`problems` and then over operations, on your current edit. An entry's estimate is -weight x dJ/dweight: the "
        "predicted change of that objective if it is set to 0 (scaling it by f predicts (1 - f) times that). "
        'Optionally restrict to `tensors` (MLP weight names) or to `neurons` (labels like "L6.633": their gate/up '
        "rows and down_proj columns). Returns the `top` entries with the highest estimates; all of them are in "
        "/work/attribute_<k>/top.json and, as one-entry screen candidates (factor 0), in candidates.json. The "
        "estimate is a derivative: for whole deletions it can be far off, and the top entries over the whole model "
        "often move the objective the opposite way; restricted to a circuit's own neurons it ranks better. Measure "
        f"candidates with screen before trusting them. Limits: {MAX_PROBLEMS} problems, top at most {MAX_TOP}."
    )
    properties = {
        "problems": {"type": "array", "items": {"type": "string"}, "description": "practice ids for the objective"},
        "top": {"type": "integer", "description": f"entries to return, at most {MAX_TOP}; default 512"},
        "tensors": {"type": "array", "items": {"type": "string"}, "description": "MLP weight names to consider"},
        "neurons": {"type": "array", "items": {"type": "string"}, "description": 'neuron labels such as "L6.633"'},
    }
    required = ("problems",)

    def run(  # type: ignore[override]  # keyword args per contract
        self,
        context: RunContext,
        problems: Any = None,
        top: Any = 512,
        tensors: Any = None,
        neurons: Any = None,
    ) -> str:
        """Validate the request, then estimate it as one model call."""
        try:
            request = self.validate(context, problems, top, tensors, neurons)
        except BadRequest as exception:
            context.refuse("bad_request", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        try:
            call = charged_call(
                context,
                kind="attribute",
                prefix="attribute",
                request=request,
                work=lambda _call_index, out_dir: context.service.attribute(request, context.store, out_dir),
            )
        except Refused as exception:
            context.refuse("budget_or_identical", self.name, error=str(exception))
            return f"Refused (free): {exception}"
        except ChargedFailure as failure:
            return f"The request failed and was NOT counted against your budget: {failure}"
        result = {**call.summary, "pass": context.calls_used(), "files_dir": f"/work/attribute_{call.call_index}"}
        if context.closed_reason:
            result["session"] = CLOSING_NOTE
        return json.dumps(result, sort_keys=True)

    @staticmethod
    def validate(context: RunContext, problems: Any, top: Any, tensors: Any, neurons: Any) -> Json:
        """The normalized request; raises BadRequest (free) for anything malformed or too large."""
        ids = distinct(problem_ids(problems, context.dev_ids), "problems")
        if len(ids) > MAX_PROBLEMS:
            raise BadRequest(f"at most {MAX_PROBLEMS} problems per call")
        if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= MAX_TOP:
            raise BadRequest(f'"top" must be an integer from 1 to {MAX_TOP}')
        request: Json = {"type": "attribute", "problems": ids, "top": top}
        if tensors is not None:
            if not isinstance(tensors, list) or not tensors:
                raise BadRequest('"tensors" must be a non-empty list of MLP weight names')
            for name in tensors:
                if not isinstance(name, str) or not MLP_WEIGHT.fullmatch(name) or name not in context.store.base.shapes:
                    raise BadRequest(f"{name!r} is not an MLP weight of the model")
            request["tensors"] = sorted(set(tensors))
        if neurons is not None:
            width = context.profile.d_mlp
            if not isinstance(neurons, list) or not neurons:
                raise BadRequest('"neurons" must be a non-empty list of labels like "L6.633"')
            for label in neurons:
                match = NEURON.fullmatch(label) if isinstance(label, str) else None
                if not match or int(match[1]) >= context.profile.n_layers or int(match[2]) >= width:
                    raise BadRequest(f"{label!r} is not a neuron label of this model (L<layer>.<index>)")
            request["neurons"] = sorted(set(neurons))
        return request
