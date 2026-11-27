"""The contract every agent tool follows, so a new tool needs only this class and a line in the registry.

A tool is provider-neutral: a name, a description, JSON-schema properties and a `run` that returns text. Drivers wrap it
in an SDK's tool format; `dispatch` applies the common policy (explanation, one call at a time, logging, output cut).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from typing import TYPE_CHECKING
from typing import Any
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext

OUT_CAP = 10_000
EXPLANATION_DESCRIPTION = (
    "3 to 8 plain-English sentences: what the last result showed, what you conclude, what you do now and why."
)


def cut_output(text: str) -> str:
    """The text the agent sees: at most OUT_CAP characters."""
    return text if len(text) <= OUT_CAP else text[:OUT_CAP] + f"\n[output cut at {OUT_CAP} characters]"


class Tool(ABC):
    """Subclasses set `name`, `description` and `properties` (JSON-schema properties of their own arguments), list the
    required ones in `required`, and implement `run`. Unless `needs_explanation` is False, the base class adds the
    required `explanation` argument to the schema; `dispatch` checks it, so `run` never sees it."""

    name: str
    description: str
    properties: dict
    required: tuple = ()
    needs_explanation: bool = True
    requires_artifacts: bool = False  # True for tools that read the interpretation artifacts (`context.artifacts`)
    section: str = "core"  # where the prompt describes the tool: core | interpretation | edit | screen

    def input_schema(self) -> Json:
        """JSON schema of the tool's arguments."""
        properties = dict(self.properties)
        required = list(self.required)
        if self.needs_explanation:
            properties["explanation"] = {"type": "string", "description": EXPLANATION_DESCRIPTION}
            required.append("explanation")
        return {"type": "object", "properties": properties, "required": required}

    def spec(self) -> Json:
        """Provider-neutral description: name, description and schema."""
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema()}

    @abstractmethod
    def run(self, context: RunContext, **arguments: Any) -> str:
        """Run the tool with the arguments the model gave (only the declared ones) and return the text the model sees.

        Args:
            context: the RunContext holding the run's state (edit store, ledger, kernel, service, logging).
            **arguments: the arguments the tool declares, as the model gave them.
        Returns:
            Plain text; `dispatch` cuts it to OUT_CAP characters.
        """
