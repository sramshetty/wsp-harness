"""The agent's tools: the `Tool` contract, the registry of tools a run offers, and `dispatch`, which applies the run's
policy to every call."""

from __future__ import annotations

from wsp.harness.tools.attribute import AttributeTool
from wsp.harness.tools.base import Tool
from wsp.harness.tools.dispatch import ToolResult, dispatch
from wsp.harness.tools.forward_pass import ForwardPassTool
from wsp.harness.tools.lora import LoraTool
from wsp.harness.tools.python import PythonTool
from wsp.harness.tools.registry import ToolRegistry
from wsp.harness.tools.sae import SaeTool
from wsp.harness.tools.screen import ScreenTool
from wsp.harness.tools.transcoder import TranscoderTool

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wsp.harness.profile import ModelProfile
    from wsp.harness.service.requests import FeedbackPolicy


def default_tools(policy: FeedbackPolicy | None = None, hooks_profile: ModelProfile | None = None) -> list[Tool]:
    """The two tools of the basic condition. `policy` is the feedback policy of the forward-pass tool; `hooks_profile`
    enables hooks on its teacher-forced requests, described with that model's point names."""
    return [PythonTool(), ForwardPassTool(policy, hooks_profile)]


def interpretation_tools() -> list[Tool]:
    """The two read-only interpretation tools of the interpretability condition (they need `context.artifacts`)."""
    return [SaeTool(), TranscoderTool()]


def screen_tools() -> list[Tool]:
    """The tools that measure many candidate weight edits (sparse specs) in one call and estimate single weights."""
    return [ScreenTool(), AttributeTool()]


def lora_tools() -> list[Tool]:
    """The low-rank edit tool of the LoRA condition (no artifacts needed)."""
    return [LoraTool()]


__all__ = [
    "AttributeTool",
    "ForwardPassTool",
    "LoraTool",
    "PythonTool",
    "SaeTool",
    "ScreenTool",
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "TranscoderTool",
    "default_tools",
    "dispatch",
    "interpretation_tools",
    "lora_tools",
    "screen_tools",
]
