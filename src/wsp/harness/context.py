"""The state of one run, which the tools share: the edit store, ledger, kernel and forward-pass service, plus the
logging every tool uses. Built by `wsp.harness.setup.build_run`; tools receive it and nothing else."""

from __future__ import annotations

import json
import logging
import os
import threading
import time

from wsp.harness.profile import ModelProfile

from typing import TYPE_CHECKING
from collections.abc import Iterable
from typing import Any
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.interp.artifacts import ScopeArtifacts
    from wsp.harness.kernel import Kernel
    from wsp.harness.service.requests import ForwardPassService
    from wsp.harness.state.edits import BaseWeights, EditStore
    from wsp.harness.state.ledger import Ledger
    from wsp.harness.tools.registry import ToolRegistry


logger = logging.getLogger(__name__)


class RunContext:
    """Everything one run owns: edit store, ledger, kernel, service, and the logs (see `build_run`)."""

    def __init__(
        self,
        run_dir: str,
        *,
        base: BaseWeights,
        store: EditStore,
        ledger: Ledger,
        kernel: Kernel,
        service: ForwardPassService,
        registry: ToolRegistry,
        dev_ids: Iterable[str],
        caps: Json,
        budget: int | None,
        min_explanation_words: int = 8,
        artifacts: ScopeArtifacts | None = None,
        profile: ModelProfile | None = None,
    ) -> None:
        self.dir = os.path.abspath(run_dir)
        self.base, self.store, self.ledger, self.kernel = base, store, ledger, kernel
        self.service, self.registry, self.dev_ids, self.caps = service, registry, set(dev_ids), caps
        self.min_words = min_explanation_words
        self.artifacts = artifacts  # the interpretation files (None in the basic condition)
        self.profile = profile or ModelProfile.gemma3_270m()  # the model's architecture facts
        self.lock = threading.Lock()  # one tool call at a time
        self._seq = 0
        self.deadline: float | None = None  # time.monotonic() at which the session closes, if the run is time-limited
        self.state: Json = {
            "budget": budget,
            "passes": ledger.used,
            "runs": 0,
            "python_blocked": 0,
            "kernel_restarts": 0,
            "refused": {},
            "unexplained_streak": 0,
            "calls": 0,
            "edit_hash": store.state_hash(),
            "tools": registry.names(),
            "done": False,
        }

    def start_clock(self, seconds: float) -> None:
        """Close the session `seconds` from now (wall-clock time, the agent's thinking and the tools' work together)."""
        self.deadline = time.monotonic() + seconds
        self.state["time_limit_s"] = seconds

    def calls_used(self) -> str:
        """Model calls used, against the budget if the run has one: "3/50" or "3 (no call limit)"."""
        budget = self.state["budget"]
        return f"{self.ledger.used}/{budget}" if budget is not None else f"{self.ledger.used} (no call limit)"

    def time_left(self) -> float | None:
        """Seconds until the session closes, or None if the run is not time-limited."""
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    def time_note(self) -> str:
        """The line a time-limited run adds to every tool result; empty otherwise."""
        seconds = self.time_left()
        return "" if seconds is None else f"\n[session time left: {seconds / 60:.0f} min]"

    def record_audit(self, kind: str, **fields: Any) -> None:
        """Append one structured audit record (a decision, refusal, forward pass...) to tool_calls.jsonl."""
        self._seq += 1
        with open(os.path.join(self.dir, "tool_calls.jsonl"), "a") as file:
            file.write(
                json.dumps({"t": round(time.time(), 3), "seq": self._seq, "kind": kind, **fields}, default=str) + "\n"
            )

    def record_event(self, record: Json) -> None:
        """Append one record of the model's session (driver events: init, assistant, user, result) to events.jsonl."""
        with open(os.path.join(self.dir, "events.jsonl"), "a") as file:
            file.write(json.dumps({"t": round(time.time(), 3), **record}, default=str) + "\n")  # a record's own t wins

    def save_state(self) -> None:
        """Write state.json (atomically) with the current counters."""
        self.state.update(
            passes=self.ledger.used,
            runs=self.kernel.runs,
            kernel_restarts=self.kernel.restarts,
            edit_hash=self.store.state_hash(),
            refused_identical=self.ledger.s["refused_identical"],
            failed_passes=self.ledger.s["failed"],
        )
        tmp_path = os.path.join(self.dir, "state.json.tmp")
        json.dump(self.state, open(tmp_path, "w"), indent=1)
        os.replace(tmp_path, os.path.join(self.dir, "state.json"))

    def refuse(self, reason: str, tool: str, **fields: Any) -> None:
        """Count and log a refused call (nothing ran, nothing was charged)."""
        self.state["refused"][reason] = self.state["refused"].get(reason, 0) + 1
        logger.info("refused %s: %s %s", tool, reason, fields or "")
        self.record_audit("refused", tool=tool, reason=reason, **fields)
        self.save_state()

    @property
    def closed_reason(self) -> str | None:
        """Why the session is closed (all tools refused): the time limit passed, the model-call budget is spent or the
        turn cap was reached."""
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "time_limit"
        if self.ledger.remaining <= 0:
            return "budget_spent"
        return "turn_cap" if self.state.get("turn_cap_reached") else None

    def explained(self, explanation: object) -> bool:
        """True when `explanation` meets the minimum word count."""
        return isinstance(explanation, str) and len(explanation.split()) >= self.min_words

    def finish(self) -> Json:
        """End of the run: export the final edit for the evaluator and close the kernel."""
        manifest = self.store.export_final(os.path.join(self.dir, "final"))
        logger.info("final edit exported: %d tensors, state %s", len(manifest["tensors"]), manifest["state_hash"][:12])
        self.state["done"] = True
        self.record_audit(
            "finish", state_hash=manifest["state_hash"], tensors=[tensor["name"] for tensor in manifest["tensors"]]
        )
        self.save_state()
        self.kernel.close()
        return manifest

    def close(self) -> None:
        """Stop the kernel and finish the logs."""
        self.kernel.close()
