"""The set of tools one run offers the agent. Experiment conditions are "which tools are registered"."""

from __future__ import annotations

import re

from wsp.harness.tools.base import Tool

from collections.abc import Iterable, Iterator
from wsp.types import Json

NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*")


class ToolRegistry:
    """The tools available to one run, looked up by name."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """Add a tool; refuses duplicates and tools that do not satisfy the contract."""
        if not isinstance(tool, Tool):
            raise TypeError(f"{tool!r} is not a Tool")
        for attribute in ("name", "description"):
            value = getattr(tool, attribute, None)
            if not isinstance(value, str) or not value:
                raise ValueError(f"tool {type(tool).__name__} must define a non-empty {attribute}")
        if not isinstance(getattr(tool, "properties", None), dict):
            raise ValueError(
                f"tool {type(tool).__name__} must define properties (a dict, empty if it takes no arguments)"
            )
        if not NAME_PATTERN.fullmatch(tool.name):
            raise ValueError(f"tool name {tool.name!r} must be lower-case letters, digits and underscores")
        if tool.name in self._tools:
            raise ValueError(f"a tool named {tool.name!r} is already registered")
        undeclared = [name for name in tool.required if name not in tool.properties]
        if undeclared:
            raise ValueError(f"tool {tool.name!r} requires undeclared properties {undeclared}")
        self._tools[tool.name] = tool

    def get(self, name: object) -> Tool | None:
        """The tool called `name`, or None."""
        return self._tools.get(name) if isinstance(name, str) else None

    def names(self) -> list[str]:
        """Registered tool names."""
        return list(self._tools)

    def specs(self) -> list[Json]:
        """Provider-neutral specs of all tools."""
        return [tool.spec() for tool in self._tools.values()]

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)
