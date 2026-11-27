"""The persistent Python kernel the agent's code runs in, inside the sandbox (stdlib + numpy; torch and tokenizers if
present).

Protocol: JSON lines on the original stdin/stdout (fds 0 and 1 are then pointed at /dev/null so C-level output cannot
corrupt it); not a security boundary, the parent validates everything. Files, all exported: /model (original weights),
/edits (current edits, one .npy per tensor) and /data (dev items), read-only, and /work (scratch, read-write). Edits are
proposed through an RPC to the parent, which applies the guard and owns the state.
Helpers (the authors' set): NAMES, load, load_original, save_edit, drop_edit, edited, tok; and save_spec."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import os
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import stnp  # noqa: E402

from typing import Any, NoReturn

MODEL, EDITS = os.environ.get("WSP_MODEL_DIR", "/model"), os.environ.get("WSP_EDITS_DIR", "/edits")
WORK, DATA = os.environ.get("WSP_WORK_DIR", "/work"), os.environ.get("WSP_DATA_DIR", "/data")
SAFE = os.path.join(MODEL, "model.safetensors")

_in, _out = os.fdopen(os.dup(0), "r"), os.fdopen(os.dup(1), "w")
_null = os.open(os.devnull, os.O_RDWR)
os.dup2(_null, 0)
os.dup2(_null, 1)


def send(message: dict[str, Any]) -> None:
    """Write one framed message to the parent."""
    _out.write(json.dumps(message) + "\n")
    _out.flush()


def recv() -> dict[str, Any]:
    """Read one framed message from the parent."""
    line = _in.readline()
    if not line:
        sys.exit(0)
    return json.loads(line)


class EditRefused(ValueError):
    """Raised by save_edit; the message is the harness's refusal."""


def _wrap(array: Any) -> Any:
    try:
        import torch

        return torch.from_numpy(np.ascontiguousarray(array))
    except Exception:
        return array


def _guards() -> None:
    """Hard blocks: no backward passes, no autograd, no importing the model classes (the network may only be run by the
    forward-pass tool)."""
    sys.modules["transformers"] = None  # type: ignore[assignment]  # `import transformers` raises ImportError
    try:
        import torch

        def blocked(*a: Any, **k: Any) -> NoReturn:
            raise RuntimeError("blocked by the harness: backward passes and autograd are not allowed")

        torch.Tensor.backward = blocked  # type: ignore[method-assign]
        torch.autograd.backward = blocked
        torch.autograd.grad = blocked
        torch.set_grad_enabled(False)
    except Exception:
        pass


NAMES = sorted(stnp.shapes(SAFE))


def load_original(name: str) -> Any:
    """The unedited tensor `name` as float32."""
    return _wrap(stnp.load_f32(SAFE, name))


def load(name: str) -> Any:
    """The tensor `name` as float32, with any edit applied."""
    file_path = os.path.join(EDITS, name + ".npy")
    return _wrap(np.load(file_path)) if os.path.exists(file_path) else load_original(name)


def edited() -> list[str]:
    """Names of the tensors with a saved edit."""
    return sorted(file_name[:-4] for file_name in os.listdir(EDITS) if file_name.endswith(".npy"))


def _rpc(method: str, **kw: Any) -> Any:
    send({"op": "rpc", "method": method, **kw})
    reply = recv()
    if not reply.get("ok"):
        raise EditRefused(reply.get("error", "refused"))
    return reply.get("result")


def save_edit(name: str, tensor: Any) -> Any:
    """Ask the parent to guard and save an edit of `name`."""
    array = tensor.detach().cpu().float().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
    proposal_dir = os.path.join(WORK, ".proposed")
    os.makedirs(proposal_dir, exist_ok=True)
    file_path = os.path.join(proposal_dir, name + ".npy")
    np.save(file_path, np.asarray(array, dtype=np.float32))
    try:
        return _rpc("save_edit", name=name, path=file_path)
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def save_spec(spec: Any) -> Any:
    """Ask the parent to realize a sparse edit spec (the format `screen` measures) and save it: every tensor, or none
    if the guard refuses any. Numpy or torch numbers and index arrays are turned into plain lists."""
    plain = json.loads(
        json.dumps(spec, default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value))
    )
    return _rpc("save_spec", spec=plain)


def drop_edit(name: str) -> Any:
    """Ask the parent to remove the edit of `name`."""
    return _rpc("drop_edit", name=name)


tok = None
try:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
except Exception:
    pass

G = {
    "__name__": "__agent__",
    "np": np,
    "NAMES": NAMES,
    "load": load,
    "load_original": load_original,
    "save_edit": save_edit,
    "save_spec": save_spec,
    "drop_edit": drop_edit,
    "edited": edited,
    "tok": tok,
    "EditRefused": EditRefused,
}


def run(code: str) -> None:
    """Execute `code` and capture stdout, the value and any error."""
    buf, value, err, start_time = io.StringIO(), None, None, time.time()
    try:
        tree = ast.parse(code, "<agent>", "exec")
        last = ast.Expression(tree.body.pop().value) if tree.body and isinstance(tree.body[-1], ast.Expr) else None  # type: ignore[attr-defined]
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(compile(tree, "<agent>", "exec"), G)
            if last is not None:
                value = eval(compile(last, "<agent>", "eval"), G)
    except BaseException:
        err = traceback.format_exc()[-4000:]
    send(
        {
            "op": "done",
            "stdout": buf.getvalue()[:300000],
            "value": None if value is None else repr(value)[:100000],
            "error": err,
            "elapsed": round(time.time() - start_time, 3),
        }
    )


def _watchdog(parent: int) -> None:
    """Exit when the parent process dies (we are re-parented): a worker must never outlive the harness, least of all one
    spinning in a loop. The thread keeps running
    during a pure-python busy loop (the GIL is switched); under bwrap, --die-with-parent does the same job."""
    while True:
        time.sleep(1.0)
        if os.getppid() != parent:
            os._exit(0)


if __name__ == "__main__":
    threading.Thread(target=_watchdog, args=(os.getppid(),), daemon=True).start()
    _guards()
    send({"op": "ready", "n_names": len(NAMES)})
    while True:
        m = recv()
        if m.get("op") == "run":
            run(m["code"])
