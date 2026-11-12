"""Locating the `values` files of a hooks request under /work, so the service never sees an agent-supplied host path."""

from __future__ import annotations

import hashlib
import os

from wsp.harness.service.requests import BadRequest

from typing import TYPE_CHECKING
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

MAX_VALUES_FILE_BYTES = 200_000_000


def attach_values_files(context: RunContext, request: Json) -> Json:
    """A copy of the validated request in which every hook with `values` also carries the host path of its file
    (`values_file`) and the file's SHA-256 (`values_sha256`, so two requests that differ only in a file's content are
    not mistaken for identical ones).

    The path the agent wrote is untrusted: it must stay inside the run's work folder after symlinks are resolved and
    name a regular file under a size cap; no file content is echoed in an error.

    Raises:
        BadRequest: the file is missing, outside /work or too large.
    """
    if not request.get("hooks"):
        return request
    work = os.path.realpath(os.path.join(context.dir, "work"))
    hooks = []
    for index, hook in enumerate(request["hooks"]):
        if "values" not in hook:
            hooks.append(hook)
            continue
        real = os.path.realpath(os.path.join(work, hook["values"][len("/work/") :]))
        if not real.startswith(work + os.sep) or not os.path.isfile(real):
            raise BadRequest(f"hook {index}: {hook['values']} does not exist under /work")
        if os.path.getsize(real) > MAX_VALUES_FILE_BYTES:
            raise BadRequest(f"hook {index}: {hook['values']} is larger than {MAX_VALUES_FILE_BYTES // 1_000_000} MB")
        digest = hashlib.sha256(open(real, "rb").read()).hexdigest()
        hooks.append({**hook, "values_file": real, "values_sha256": digest})
    return {**request, "hooks": hooks}
