"""`python`: run code in the persistent sandboxed kernel."""

from __future__ import annotations

from wsp.harness.tools.base import Tool, cut_output

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from wsp.harness.context import RunContext


class PythonTool(Tool):
    """Run Python in the persistent kernel."""

    name = "python"
    description = (
        "Run Python in a persistent kernel (CPU, no network). /model holds the original weights (read-only), /data "
        "the practice problems (read-only), /work is yours. "
        "Helpers: NAMES, load(name), load_original(name), save_edit(name, tensor), drop_edit(name), edited(), tok. "
        "Output is cut at 10,000 characters."
    )
    properties = {"code": {"type": "string"}}
    required = ("code",)

    def run(self, context: RunContext, code: str = "") -> str:  # type: ignore[override]  # keyword args per contract
        """Run `code` in the kernel."""
        before = context.store.state_hash()
        result = context.kernel.run(code)
        if result.status == "blocked":
            context.state["python_blocked"] += 1
        context.record_audit(
            "python",
            code=code,
            status=result.status,
            text=cut_output(result.text),
            s=round(result.elapsed, 3),
            runs=context.kernel.runs,
        )
        if context.store.state_hash() != before:
            context.record_audit("edit_hash", state_hash=context.store.state_hash(), edited=context.store.edited())
        context.save_state()
        return result.text if result.text else "(no output)"
