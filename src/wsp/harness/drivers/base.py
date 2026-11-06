"""What the run loop needs from a model provider. A driver wraps one SDK: it exposes the run's tools in the
SDK's format, enforces "only these tools" the SDK's way, runs the model <-> tool cycle for one prompt, and writes
events in the shared format (`RunContext.record_event`). Each driver keeps its own conversation state; nothing here is
provider-specific."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Outcome:
    """How one query ended.

    Attributes:
        turns: assistant turns the model took during the query.
        used_tool: the model called at least one tool.
        capped: the per-query turn cap ended the query, not the model (the work is not finished).
        failure: None for a normal end, else why the query failed (for example "result:error_during_execution").
    """

    turns: int
    used_tool: bool
    capped: bool = False
    failure: str | None = None


class Driver(ABC):
    """What the run loop needs from an agent backend: open, query, close."""

    @abstractmethod
    async def open(self) -> None:
        """Start a fresh conversation (a handoff closes one and opens another)."""

    @abstractmethod
    async def query(self, prompt: str) -> Outcome:
        """Send a prompt and run the model <-> tool cycle until the model ends its message. Returns an Outcome."""

    @abstractmethod
    async def close(self) -> None:
        """End the conversation."""
