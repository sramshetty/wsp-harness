"""Reading JSON the agent wrote under /work (a request's texts, a list of candidate edits)."""

from __future__ import annotations

import json
import os

from wsp.harness.service.requests import BadRequest

from typing import TYPE_CHECKING, Any
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

MAX_WORK_FILE_BYTES = 20_000_000


def read_work_json(context: RunContext, path: str, field: str) -> Any:
    """The JSON content of a file the agent wrote under /work, named in the request's `field`.

    The sandbox writes /work, so the path is untrusted: it must stay inside the run's work folder after symlinks are
    resolved, name a regular file under a size cap, and no file content is ever echoed back in an error.

    Raises:
        BadRequest: the path is outside /work, missing, too large or not valid JSON.
    """
    if not path.startswith("/work/"):
        raise BadRequest(f'"{field}" given as a path must be a file under /work/')
    work = os.path.realpath(os.path.join(context.dir, "work"))
    real = os.path.realpath(os.path.join(work, path[len("/work/") :]))
    if not real.startswith(work + os.sep) or not os.path.isfile(real):
        raise BadRequest(f'"{field}" file {path} does not exist under /work')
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
