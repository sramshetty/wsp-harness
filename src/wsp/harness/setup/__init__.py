"""Everything done before the agent starts: stage the model, build the data package (`datapkg`), start the kernel and
assemble the run's context. The model never calls any of this."""

from __future__ import annotations

import os

from wsp.harness.context import RunContext
from wsp.harness.kernel import Kernel, SandboxSpec, launch_plain
from wsp.harness.kernel.edit_bridge import EditBridge
from wsp.harness.service.requests import CAPS
from wsp.harness.setup.staging import stage_model
from wsp.harness.profile import ModelProfile
from wsp.harness.state.edits import BaseWeights, EditStore
from wsp.harness.state.ledger import Ledger
from wsp.harness.tools import Tool, ToolRegistry, default_tools

from typing import TYPE_CHECKING
from collections.abc import Iterable
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.interp.artifacts import ScopeArtifacts
    from wsp.harness.kernel.sandbox import Launcher
    from wsp.harness.service.requests import FeedbackPolicy, ForwardPassService


def build_run(
    run_dir: str,
    model_dir: str,
    data_dir: str,
    service: ForwardPassService,
    *,
    budget: int | None,
    dev_ids: Iterable[str],
    tools: Iterable[Tool] | None = None,
    policy: FeedbackPolicy | None = None,
    launcher: Launcher = launch_plain,
    caps: Json = CAPS,
    timeout: float = 900.0,
    mem_mb: int = 8000,
    max_runs: int = 300,
    min_explanation_words: int = 8,
    allow_unsafe_launcher: bool = False,
    artifacts: ScopeArtifacts | None = None,
) -> RunContext:
    """Assemble one run and return its RunContext.

    Args:
        run_dir: the run folder (created if missing; an existing one resumes its ledger and edits).
        model_dir: the model directory with model.safetensors.
        data_dir: the agent's data package (mounted read-only as /data).
        service: the forward-pass service (real or fake).
        budget: forward passes the agent may spend, or None for no limit (a run limited by time instead).
        dev_ids: the practice problem ids the agent may use.
        tools: the Tool instances to offer (the experiment condition); default: `default_tools(policy)`.
        policy: the feedback policy of the default forward-pass tool (ignored when `tools` is given).
        launcher: how the kernel worker is started (`launch_bwrap` for real runs).
        caps: the request caps (default: the authors').
        timeout: seconds one kernel run may take.
        mem_mb: memory one kernel run may use.
        max_runs: how many code runs the agent may make.
        min_explanation_words: the shortest explanation a call may carry.
        allow_unsafe_launcher: required to use the unconfined plain launcher (tests and development only).
        artifacts: the verified interpretation files; required if any offered tool reads them (`requires_artifacts`).
    """
    if launcher is launch_plain and not allow_unsafe_launcher:
        raise RuntimeError(
            "the plain launcher does not confine the agent's code (it could read the held-out data); pass "
            "allow_unsafe_launcher=True for tests and development only"
        )
    run_dir = os.path.abspath(run_dir)
    for folder in ("work", "edits", "requests", "final"):
        os.makedirs(os.path.join(run_dir, folder), exist_ok=True)
    profile = ModelProfile.from_model_dir(model_dir)
    if profile.weight_dtype != "bfloat16":
        raise ValueError(
            f"the checkpoint stores {profile.weight_dtype} weights, but the edit store rounds edits to bfloat16: "
            "other weight types are not supported yet"
        )
    caps = profile.apply_caps(caps)
    base = BaseWeights(os.path.join(model_dir, "model.safetensors"))
    store = EditStore(base, os.path.join(run_dir, "edits"), protected=profile.protected)
    ledger = Ledger(os.path.join(run_dir, "ledger.json"), budget)
    bridge = EditBridge(store, os.path.join(run_dir, "work", ".proposed"))
    spec = SandboxSpec(
        os.path.join(run_dir, "work"), os.path.join(run_dir, "edits"), stage_model(run_dir, model_dir), data_dir
    )
    kernel = Kernel(spec, launcher, bridge, timeout=timeout, mem_mb=mem_mb, max_runs=max_runs)
    registry = ToolRegistry(default_tools(policy) if tools is None else tools)
    needing = [tool.name for tool in registry if tool.requires_artifacts]
    if needing and artifacts is None:
        raise ValueError(f"the tools {needing} read the interpretation artifacts, but none were given")
    context = RunContext(
        run_dir,
        base=base,
        store=store,
        ledger=ledger,
        kernel=kernel,
        service=service,
        registry=registry,
        dev_ids=dev_ids,
        caps=caps,
        budget=budget,
        min_explanation_words=min_explanation_words,
        artifacts=artifacts,
        profile=profile,
    )
    if artifacts is not None:  # what the run was given, so the record says exactly which files were readable
        context.record_audit(
            "artifacts",
            root=artifacts.root,
            model_id=artifacts.model_id,
            source_revision=artifacts.manifest.get("source_revision"),
            files=artifacts.file_hashes(),
        )
    return context
