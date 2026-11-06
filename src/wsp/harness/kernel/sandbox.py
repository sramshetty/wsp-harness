"""Where and how the kernel worker runs: the sandbox spec, its environment and the two launchers.

`plain` is an ordinary subprocess and UNSAFE (tests and development only: the agent's code could read anything the
user can); `bwrap` confines it (no network, no GPU, /model, /edits and /data read-only, /work writable) and is the
one for real runs."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

RUNTIME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")


@dataclass
class SandboxSpec:
    """Host paths the sandbox mounts (work, edits, model, data, worker code) and the interpreter to run."""

    work_dir: str
    edits_dir: str
    model_dir: str
    data_dir: str
    runtime_dir: str = RUNTIME_DIR
    python: str = sys.executable


Launcher = Callable[[SandboxSpec], subprocess.Popen[bytes]]  # starts the kernel worker for a spec


def _env(spec: SandboxSpec, sandboxed: bool) -> dict[str, str]:
    choose = lambda host_value, sandbox_value: sandbox_value if sandboxed else host_value
    return {
        "WSP_MODEL_DIR": choose(spec.model_dir, "/model"),
        "WSP_EDITS_DIR": choose(spec.edits_dir, "/edits"),
        "WSP_WORK_DIR": choose(spec.work_dir, "/work"),
        "WSP_DATA_DIR": choose(spec.data_dir, "/data"),
        "OMP_NUM_THREADS": "4",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "HOME": choose(spec.work_dir, "/work"),
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
    }


def launch_plain(spec: SandboxSpec) -> subprocess.Popen[bytes]:
    """UNSAFE: no confinement. For tests and development only."""
    return subprocess.Popen(
        [spec.python, os.path.join(spec.runtime_dir, "kernel_worker.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        cwd=spec.work_dir,
        env=_env(spec, False),
        start_new_session=True,
        bufsize=0,
    )


def _link_alias(python: str) -> str | None:
    """The unresolved install directory a symlinked interpreter points at (…/bin/python -> <alias>/bin/python3.11), or
    None if it is not a link."""
    if not os.path.islink(python):
        return None
    target = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(python)), os.readlink(python)))
    return os.path.dirname(os.path.dirname(target))


def bwrap_command(spec: SandboxSpec) -> list[str]:
    """The bubblewrap command line: no network (unshare-all), no GPU (a minimal /dev), a cleared environment (`env -i`:
    bubblewrap 0.4.0 on Ubuntu 20.04 has no --clearenv), and ONLY these mounts: the python install (read-only),
    /model, /edits, /data (read-only), /work (read-write) and the two runtime files. The held-out data, the repo, the
    logs and ~/.claude are not mounted."""
    bases = sorted(
        {
            os.path.realpath(sys.prefix),
            os.path.realpath(sys.base_prefix),
            os.path.dirname(os.path.dirname(os.path.realpath(spec.python))),
        }
    )
    cmd = [
        "env",
        "-i",
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--symlink",
        "usr/bin",
        "/bin",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    for base in bases:
        cmd += ["--ro-bind", base, base]
    alias = _link_alias(
        spec.python
    )  # a venv's python links to a symlinked install dir; the link's target path must resolve inside too
    if alias and alias not in bases:
        cmd += ["--ro-bind", os.path.realpath(alias), alias]
    cmd += [
        "--ro-bind",
        spec.model_dir,
        "/model",
        "--ro-bind",
        spec.edits_dir,
        "/edits",
        "--ro-bind",
        spec.data_dir,
        "/data",
        "--bind",
        spec.work_dir,
        "/work",
        "--ro-bind",
        spec.runtime_dir,
        "/opt/runtime",
        "--chdir",
        "/work",
    ]
    for k, v in _env(spec, True).items():
        cmd += ["--setenv", k, v]
    return cmd + [spec.python, "/opt/runtime/kernel_worker.py"]


def launch_bwrap(spec: SandboxSpec) -> subprocess.Popen[bytes]:
    """Start the worker under bubblewrap with the mounts and limits in `spec`."""
    return subprocess.Popen(
        bwrap_command(spec),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        bufsize=0,
    )
