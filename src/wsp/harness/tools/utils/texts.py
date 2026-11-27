"""Reading JSON the agent names by path: under /work (a request's texts, a list of candidate edits) or /data."""

from __future__ import annotations

import json
import os

from wsp.harness.service.requests import BadRequest

from typing import TYPE_CHECKING, Any
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

MAX_WORK_FILE_BYTES = 20_000_000


def read_work_json(context: RunContext, path: str, field: str, data: bool = False) -> Any:
    """The JSON content of a file the agent wrote under /work (or, with `data`, one under the read-only /data), named
    in the request's `field`.

    The sandbox writes /work, so the path is untrusted: it must stay inside its folder after symlinks are resolved,
    name a regular file under a size cap, and no file content is ever echoed back in an error.

    Raises:
        BadRequest: the path is outside the allowed folders, missing, too large or not valid JSON.
    """
    roots = {"/work/": os.path.join(context.dir, "work")}
    if data:
        roots["/data/"] = context.kernel.spec.data_dir
    prefix = next((prefix for prefix in roots if path.startswith(prefix)), None)
    if prefix is None:
        raise BadRequest(f'"{field}" given as a path must be a file under {" or ".join(roots)}')
    root = os.path.realpath(roots[prefix])
    real = os.path.realpath(os.path.join(root, path[len(prefix) :]))
    if not real.startswith(root + os.sep) or not os.path.isfile(real):
        raise BadRequest(f'"{field}" file {path} does not exist under {prefix.rstrip("/")}')
    if os.path.getsize(real) > MAX_WORK_FILE_BYTES:
        raise BadRequest(f'"{field}" file {path} is larger than {MAX_WORK_FILE_BYTES // 1_000_000} MB')
    try:
        with open(real) as file:
            return json.load(file)
    except ValueError:
        raise BadRequest(f'"{field}" file {path} is not valid JSON') from None


def resolve_texts_file(context: RunContext, request: Json | None) -> Json | None:
    """If `texts` is a path under /work, return the request with the file's contents (a JSON list of strings) instead.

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
    return {**request, "texts": read_work_json(context, request["texts"], "texts")}
