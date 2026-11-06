"""The agent's tools: the `Tool` contract, the registry of tools a run offers, and `dispatch`, which applies the run's
policy to every call."""

from __future__ import annotations

from wsp.harness.tools.base import Tool
from wsp.harness.tools.dispatch import ToolResult, dispatch
from wsp.harness.tools.forward_pass import ForwardPassTool
from wsp.harness.tools.python_tool import PythonTool
from wsp.harness.tools.registry import ToolRegistry

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wsp.harness.service.requests import FeedbackPolicy


def default_tools(policy: FeedbackPolicy | None = None) -> list[Tool]:
    """The two tools of the basic condition. `policy` is the feedback policy of the forward-pass tool."""
    return [PythonTool(), ForwardPassTool(policy)]


__all__ = ["ForwardPassTool", "PythonTool", "Tool", "ToolRegistry", "ToolResult", "default_tools", "dispatch"]
