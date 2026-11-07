"""The parent side of the agent's Python kernel: enforces the run cap, wall-clock, memory and output limits, scans
code for forbidden patterns, answers the worker's edit RPCs, and restarts the worker after a kill (variables are
lost; files in /work persist). The edit state is not in the sandbox: the worker proposes edits and the parent
applies the edit guard."""

from __future__ import annotations

import json
import logging
import os
import select
import signal
import subprocess
import time
from dataclasses import dataclass

from wsp.harness.kernel.scan import scan_code

from typing import TYPE_CHECKING
from collections.abc import Callable
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.kernel.sandbox import Launcher, SandboxSpec


def _descendants(process_id: int) -> list[int]:
    kids: dict[int, list[int]] = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                stat = open(f"/proc/{entry}/stat").read()
                kids.setdefault(int(stat[stat.rindex(")") + 2 :].split()[1]), []).append(int(entry))
            except OSError:
                pass
    found, todo = [], [process_id]
    while todo:
        current = todo.pop()
        found.append(current)
        todo += kids.get(current, [])
    return found


def _rss_mb(process_id: int) -> int:
    total = 0
    for pid in _descendants(process_id):
        try:
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) // 1024
        except OSError:
            pass
    return total


logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    """Outcome of one kernel execution."""

    status: str  # ok | error | timeout | memory | crashed | blocked | limit
    text: str  # what the agent sees
    elapsed: float = 0.0
    counted: bool = True


class Kernel:
    """A persistent Python worker (sandboxed in real runs) that the agent's code runs in."""

    proc: subprocess.Popen[bytes]  # the worker; None before _start() and after _kill()

    def __init__(
        self,
        spec: SandboxSpec,
        launcher: Launcher,
        on_rpc: Callable[[Json], Json],
        *,
        timeout: float = 900.0,
        mem_mb: int = 8000,
        max_runs: int = 300,
        out_cap: int = 10_000,
    ) -> None:
        self.spec, self.launcher, self.on_rpc = spec, launcher, on_rpc
        self.timeout, self.mem_mb, self.max_runs, self.out_cap = timeout, mem_mb, max_runs, out_cap
        self.runs, self.proc, self._buf = 0, None, b""  # type: ignore[assignment]  # proc is set by _start()
        self.restarts, self._oom = 0, False

    # -- process management
    def _start(self) -> None:
        os.makedirs(self.spec.work_dir, exist_ok=True)
        self.proc, self._buf = self.launcher(self.spec), b""
        ready_message = self._readmsg(time.time() + 120)
        if not ready_message or ready_message.get("op") != "ready":
            raise RuntimeError(f"kernel worker did not start: {ready_message}")

    def _kill(self) -> None:
        if self.proc is None:
            return
        for descendant_pid in _descendants(self.proc.pid):
            try:
                os.kill(descendant_pid, signal.SIGKILL)
            except OSError:
                pass
        self.proc.wait()
        self.proc = None  # type: ignore[assignment]  # no process until _start()

    def close(self) -> None:
        """Kill the worker."""
        self._kill()

    def _send(self, message: Json) -> None:
        self.proc.stdin.write((json.dumps(message) + "\n").encode())  # type: ignore[union-attr]  # launched with pipes
        self.proc.stdin.flush()  # type: ignore[union-attr]

    def _readmsg(self, deadline: float) -> Json | None:
        """The next protocol message, or None on timeout / worker exit."""
        while b"\n" not in self._buf:
            wait = deadline - time.time()
            if wait <= 0:
                return None
            readable, _, _ = select.select([self.proc.stdout], [], [], min(wait, 0.25))  # type: ignore[type-var]
            if readable:
                chunk = os.read(self.proc.stdout.fileno(), 1 << 20)  # type: ignore[union-attr]
                if not chunk:
                    return None
                self._buf += chunk
            elif self.proc.poll() is not None:
                return None
            if self.proc.poll() is None and _rss_mb(self.proc.pid) > self.mem_mb:
                self._oom = True
                return None
        line, _, self._buf = self._buf.partition(b"\n")
        return json.loads(line)

    # -- running code
    def run(self, code: str) -> RunResult:
        """Execute `code` in the worker and return its result."""
        blocked_reason = scan_code(code)
        if blocked_reason:
            return RunResult("blocked", f"BLOCKED (not run, not counted): {blocked_reason}.", counted=False)
        if self.runs >= self.max_runs:
            return RunResult("limit", f"The limit of {self.max_runs} code runs is reached.", counted=False)
        self.runs += 1
        self._oom = False
        if self.proc is None or self.proc.poll() is not None:
            self._kill()
            self._start()
        start_time = time.time()
        self._send({"op": "run", "code": code})
        deadline = start_time + self.timeout
        while True:
            message = self._readmsg(deadline)
            if message is None:
                break
            if message["op"] == "rpc":
                try:
                    reply = {"op": "rpc_result", "ok": True, "result": self.on_rpc(message)}
                except Exception as error:  # EditRefused and anything else: the message goes back to the kernel
                    reply = {"op": "rpc_result", "ok": False, "error": str(error)}
                self._send(reply)
            elif message["op"] == "done":
                return self._result(message, time.time() - start_time)
        # no 'done': timeout, memory kill, or the worker died
        oom, dead = self._oom, self.proc.poll() is not None
        self._kill()
        self.restarts += 1
        logger.error(
            "the kernel was killed and restarted (%s) after %.0fs; restarts so far: %d",
            "memory" if oom else "crashed" if dead else "timeout",
            time.time() - start_time,
            self.restarts,
        )
        if oom:
            return RunResult(
                "memory",
                f"KILLED: the run used more than {self.mem_mb} MB. The kernel was restarted: variables are lost, files "
                "in /work remain.",
                time.time() - start_time,
            )
        if dead:
            return RunResult(
                "crashed",
                "The kernel process died. It was restarted: variables are lost, files in /work remain.",
                time.time() - start_time,
            )
        return RunResult(
            "timeout",
            f"TIMED OUT after {self.timeout:g} s. The kernel was restarted: variables are lost, files in /work remain.",
            time.time() - start_time,
        )

    def _result(self, message: Json, elapsed: float) -> RunResult:
        parts = []
        if message["stdout"]:
            parts.append(message["stdout"].rstrip("\n"))
        if message["value"] is not None:
            parts.append(message["value"])
        if message["error"]:
            parts.append(message["error"].rstrip("\n"))
        text = "\n".join(parts)
        if len(text) > self.out_cap:
            text = text[: self.out_cap] + f"\n[output cut at {self.out_cap} characters]"
        return RunResult("error" if message["error"] else "ok", text, elapsed)
