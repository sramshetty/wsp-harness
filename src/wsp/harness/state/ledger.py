"""The forward-pass budget ledger (the authors' rules): a pass is charged only when it RETURNS; a failed request is
free; an identical request
(same JSON, same edit state) is refused for free; a pass costs one unit at any size. Persisted atomically after every
change, so a crash can neither
refund nor double-charge, and reloading a ledger resumes the same budget."""

from __future__ import annotations

import hashlib
import json
import os
import time

from wsp.types import Json


class Refused(Exception):
    """A request refused for free; the message is what the agent sees."""


def request_hash(request: Json, edit_state_hash: str) -> str:
    """Identify a request under a given edit state, so repeats are free."""
    return hashlib.sha256((json.dumps(request, sort_keys=True) + "|" + edit_state_hash).encode()).hexdigest()


class Ledger:
    """Counts the forward-pass budget and remembers which requests were already paid for."""

    def __init__(self, path: str, budget: int | None) -> None:
        """Args:
        path: the ledger file (reloaded if it exists).
        budget: model calls the agent may spend, or None for no limit (a run limited by time instead)."""
        self.path = path
        if os.path.exists(path):
            self.s = json.load(open(path))
            if self.s["budget"] != budget:
                raise ValueError(f"ledger {path} has budget {self.s['budget']}, asked for {budget}")
        else:
            self.s = {
                "budget": budget,
                "used": 0,
                "committed": [],
                "failed": 0,
                "refused_identical": 0,
                "refused_exhausted": 0,
                "pending": None,
            }
            self._save()

    def _save(self) -> None:
        tmp = self.path + ".tmp"
        json.dump(self.s, open(tmp, "w"), indent=1)
        os.replace(tmp, self.path)

    @property
    def used(self) -> int:
        """Passes spent so far."""
        return self.s["used"]

    @property
    def remaining(self) -> float:
        """Passes left (infinite without a budget)."""
        return float("inf") if self.s["budget"] is None else self.s["budget"] - self.s["used"]

    def reserve(self, request: Json, edit_state_hash: str) -> str:
        """Check a request and mark it pending. Raises Refused (free) if the budget is spent or the request repeats an
        earlier committed one."""
        digest = request_hash(request, edit_state_hash)
        if self.remaining <= 0:
            self.s["refused_exhausted"] += 1
            self._save()
            raise Refused(
                f"the forward-pass budget is spent ({self.s['used']}/{self.s['budget']}); make your final choice now"
            )
        if any(committed["hash"] == digest for committed in self.s["committed"]):
            self.s["refused_identical"] += 1
            self._save()
            raise Refused(
                "identical to an earlier request with unchanged edits: refused without cost (change the request or the "
                "edit)"
            )
        self.s["pending"] = {"hash": digest, "type": request.get("type"), "t": time.time()}
        self._save()
        return digest

    def commit(self, request_hash: str, extra: Json | None = None) -> int:
        """Record a successful request."""
        assert self.s["pending"] and self.s["pending"]["hash"] == request_hash
        self.s["used"] += 1
        self.s["committed"].append(
            {
                "k": self.s["used"],
                "hash": request_hash,
                "type": self.s["pending"]["type"],
                "t": time.time(),
                **(extra or {}),
            }
        )
        self.s["pending"] = None
        self._save()
        return self.s["used"]

    def fail(self, request_hash: str) -> None:
        """Record a failed request (not charged)."""
        self.s["pending"] = None
        self.s["failed"] += 1
        self._save()
