"""Hooks on a teacher-forced pass: where in the model to look or intervene, and on which token positions.

A hook names a point (`L12.attn_in`, an alias of the model profile with its layer, or a module path of the model with an
optional `:input` or `:output`) and an action: `capture` the activations, `add` or `replace` them with values from a
file, `scale` them (optionally on a slice of the last dimension) or `ablate` them (scale by zero). A position holds the
activation at a token, which predicts the next token. The pure parts (validation, positions, parsing a point) live here;
the torch hooks themselves are installed by the service.

A generation request can carry hooks too, so an intervention is judged by the answers the model then writes (whether
they are right, and whether they stop), not only by teacher-forced log-probs. There the positions are not known in
advance, so the selector is "generated" (every position that predicts a generated token) or "all", values are one
vector for every position, and nothing can be captured."""

from __future__ import annotations

import math
import re

from wsp.harness.profile import ModelProfile, UnknownPoint
from wsp.harness.service.requests import BadRequest

from typing import Any
from wsp.types import Json

ACTIONS = ("capture", "add", "replace", "scale", "ablate")
HOOK_KEYS = {"point", "action", "values", "factor", "dims"}
MAX_HOOKS = 16
MAX_HOOK_ROWS = 200_000
MAX_POSITIONS = 64
MAX_FACTOR = 1e6
ALIAS_POINT = re.compile(r"L(\d+)\.([a-z_]+)")


def validate_hooks(hooks: Any, positions: Any) -> Json:
    """The normalized `{"hooks": [...], "positions": ...}` of a request, or raise BadRequest.

    Args:
        hooks: the agent's hook list.
        positions: the agent's position selector (required with hooks).
    """
    if not isinstance(hooks, list) or not 1 <= len(hooks) <= MAX_HOOKS:
        raise BadRequest(f'"hooks" must be a list of 1 to {MAX_HOOKS} hooks')
    return {
        "hooks": [_validate_hook(hook, index) for index, hook in enumerate(hooks)],
        "positions": _positions(positions),
    }


GENERATION_POSITIONS = ("generated", "all")


def validate_generation_hooks(hooks: Any, positions: Any) -> Json:
    """The normalized `{"hooks": [...], "positions": ...}` of a generation request, or raise BadRequest.

    Args:
        hooks: the agent's hook list (no capture).
        positions: "generated" (default) or "all".
    """
    if not isinstance(hooks, list) or not 1 <= len(hooks) <= MAX_HOOKS:
        raise BadRequest(f'"hooks" must be a list of 1 to {MAX_HOOKS} hooks')
    positions = "generated" if positions is None else positions
    if positions not in GENERATION_POSITIONS:
        raise BadRequest(
            '"positions" of a generation request must be "generated" (the positions that predict the generated tokens) '
            'or "all"'
        )
    normalized = [_validate_hook(hook, index) for index, hook in enumerate(hooks)]
    if any(hook["action"] == "capture" for hook in normalized):
        raise BadRequest("capture is not available on generation passes: capture on a teacher_forced pass")
    return {"hooks": normalized, "positions": positions}


def _validate_hook(hook: Any, index: int) -> Json:
    where = f"hook {index}"
    if not isinstance(hook, dict) or set(hook) - HOOK_KEYS:
        raise BadRequest(f"{where} must be an object with keys among {sorted(HOOK_KEYS)}")
    point, action = hook.get("point"), hook.get("action")
    if not isinstance(point, str) or not 1 <= len(point) <= 200:
        raise BadRequest(f'{where}: "point" must be a string, for example "L12.attn_in" or a module path')
    if action not in ACTIONS:
        raise BadRequest(f'{where}: "action" must be one of {list(ACTIONS)}')
    allowed = {
        "capture": set(),
        "add": {"values"},
        "replace": {"values"},
        "scale": {"factor", "dims"},
        "ablate": {"dims"},
    }
    extra = set(hook) - {"point", "action"} - allowed[action]
    if extra:
        raise BadRequest(f"{where}: {action} does not take {sorted(extra)}")
    normalized: Json = {"point": point, "action": action}
    if action in ("add", "replace"):
        values = hook.get("values")
        if not isinstance(values, str) or not values.startswith("/work/") or not values.endswith(".npy"):
            raise BadRequest(f'{where}: "values" must be the path of a .npy file under /work/')
        normalized["values"] = values
    if action == "scale":
        factor = hook.get("factor")
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not math.isfinite(factor):
            raise BadRequest(f'{where}: "factor" must be a finite number')
        if abs(factor) > MAX_FACTOR:
            raise BadRequest(f'{where}: "factor" must be at most {MAX_FACTOR:g} in size')
        normalized["factor"] = factor
    if "dims" in hook:
        dims = hook["dims"]
        if (
            not isinstance(dims, list)
            or len(dims) != 2
            or not all(isinstance(d, int) and not isinstance(d, bool) for d in dims)
            or not 0 <= dims[0] < dims[1]
        ):
            raise BadRequest(f'{where}: "dims" must be [start, stop] with 0 <= start < stop')
        normalized["dims"] = dims
    return normalized


def _positions(positions: Any) -> Any:
    if positions == "all":
        return "all"
    if (
        isinstance(positions, list)
        and 1 <= len(positions) <= MAX_POSITIONS
        and all(isinstance(p, int) and not isinstance(p, bool) for p in positions)
    ):
        return positions
    if isinstance(positions, dict) and set(positions) <= {"from_end_of", "count", "occurrence"}:
        text, count = positions.get("from_end_of"), positions.get("count")
        occurrence = positions.get("occurrence", "last")
        if (
            isinstance(text, str)
            and text
            and isinstance(count, int)
            and not isinstance(count, bool)
            and 1 <= count <= MAX_POSITIONS
            and occurrence in ("first", "last")
        ):
            return {"from_end_of": text, "count": count, "occurrence": occurrence}
    raise BadRequest(
        '"positions" must be "all", a list of 1 to 64 integers (negative counts from the end), or '
        '{"from_end_of": "<text in every text>", "count": n, "occurrence": "last"|"first"}'
    )


def parse_point(point: str, profile: ModelProfile) -> tuple[str, str]:
    """The (module path, side) a point names: `L<layer>.<alias>` through the profile, or a raw module path."""
    try:
        match = ALIAS_POINT.fullmatch(point)
        if match:
            if match.group(2) not in profile.points:
                raise UnknownPoint(f"unknown point name {match.group(2)!r}: use one of {profile.aliases()}")
            return profile.resolve(match.group(2), int(match.group(1)))
        return profile.resolve(point)
    except UnknownPoint as error:
        raise BadRequest(str(error)) from None


def resolve_positions(selector: Any, text: str, offsets: list[tuple[int, int]], text_index: int) -> list[int]:
    """The token positions of one text the selector names.

    Args:
        selector: a normalized selector ("all", a list of integers, or a `from_end_of` object).
        text: the text.
        offsets: the character span of each token (special tokens have the empty span (0, 0)).
        text_index: the text's number, for error messages.

    Raises:
        BadRequest: a position outside the text, or a substring that is not in it.
    """
    count = len(offsets)
    if selector == "all":
        return list(range(count))
    if isinstance(selector, list):
        if not all(-count <= p < count for p in selector):
            raise BadRequest(f"a position is outside text {text_index} ({count} tokens)")
        return [p % count for p in selector]
    needle = selector["from_end_of"]
    found = text.find(needle) if selector["occurrence"] == "first" else text.rfind(needle)
    if found < 0:
        raise BadRequest(f"text {text_index} does not contain {needle!r}")
    last_char = found + len(needle) - 1
    token = next((i for i, (start, stop) in enumerate(offsets) if start <= last_char < stop), None)
    if token is None:
        raise BadRequest(f"no token of text {text_index} covers the end of {needle!r}")
    return list(range(token, min(token + selector["count"], count)))


def describe(profile: ModelProfile) -> str:
    """The text that tells the agent how hooks work, with this model's point names."""
    from wsp.harness.profile import POINT_DESCRIPTIONS

    names = "; ".join(
        f"{name} = {POINT_DESCRIPTIONS[name]}" for name in profile.aliases() if name in POINT_DESCRIPTIONS
    )
    return (
        'HOOKS (an option of teacher_forced requests; still one model call): add "positions" and "hooks" to look '
        "inside the model or intervene during one forward pass; no weights change. positions: a list of token "
        'positions (negative counts from the end), or {"from_end_of": "<text>", "count": n} (the token that '
        'ends the last occurrence of that text in every text, and the tokens after it, n in all), or "all". A '
        'position holds the activation at a token, which predicts the next token. hooks: a list of {"point", '
        '"action", ...}. point: "L<layer>.<name>" with <name> one of: '
        + (names or "(none for this model)")
        + ", or a module path of the model with an optional :input or :output (output by default). action: capture "
        "(writes /work/fwd_<k>/hook_<i>.npy [rows, width] and rows.npy [rows, 2] holding (text, position)), add or "
        "replace (values: a /work .npy file of shape [width] or [rows, width], in the order of rows.npy), scale "
        "(factor, optional dims [start, stop] of the last dimension) or ablate (scale by 0; optional dims). Hooks on "
        "the same point apply in list order, and the log-probs and top-k the request returns come from the patched "
        'run. A generate request also takes "hooks" (add, replace, scale or ablate; no capture), so you can see what '
        "an intervention does to the answers the model writes before you look for weights that implement it: "
        '"positions" is then "generated" (default: every position that predicts a generated token, starting with the '
        'last prompt token) or "all", and values must be a single vector [width]. The hooks act on the model the '
        'request names; with "both" they act on the edited weights only, so the paired difference is hooked edited '
        "minus unhooked original (with no edit saved, that is the effect of the hooks alone)."
    )
