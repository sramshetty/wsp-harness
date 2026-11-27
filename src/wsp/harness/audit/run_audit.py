"""After-the-fact audit of a run folder: did the run stay inside the harness's rules, and are its records consistent?

Checks: (1) the tool-call log has only known kinds; (2) the ledger, request files and forward records agree; (3) the
edit hash chain is continuous and its final state equals the exported manifest and the recomputed tensor hashes;
(4) no secret (an Anthropic token pattern or a given literal) appears anywhere in the folder; (5) the model's event
stream used only the allowed tools, and its init message listed exactly them."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re

import numpy as np

from wsp.harness.kernel.runtime import stnp

from collections.abc import Iterable
from wsp.types import Json

CHARGED_KINDS = {"forward", "scope", "screen", "attribute"}  # records of calls that ran the model and cost one unit
KINDS = {
    "python",
    "refused",
    "edit_hash",
    "finish",
    "audit_hook",
    "notice",
    "harness_error",
    "artifacts",
    "lora",
    "start_edit",
} | CHARGED_KINDS
SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}|CLAUDE_CODE_OAUTH_TOKEN\s*[=:]\s*\S{8,}")


def _jsonl(path: str, issues: list[str] | None = None) -> list[Json]:
    """Records of a JSON-lines file; an unparseable line is reported as an issue (never a crash: a corrupt log is
    exactly what an audit must surface)."""
    rows: list[Json] = []
    if not os.path.exists(path):
        return rows
    for line_number, line in enumerate(open(path, errors="replace"), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if issues is not None:
                issues.append(f"unparseable line {line_number} in {os.path.basename(path)}")
    return rows


def tools_used(events: list[Json]) -> list[str]:
    """Names of every tool the model called, from the event stream: tool_use blocks inside assistant records (the real
    shape), or a bare tool_use record."""
    names = set()
    for event in events:
        if event.get("type") == "tool_use":
            names.add(event["name"])
        for block in event.get("blocks") or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                names.add(block["name"])
    return sorted(names)


DEFAULT_TOOLS = ("python", "forward_pass")


def recorded_tools(run_dir: str) -> tuple[str, ...]:
    """The names of the tools the run offered, from state.json (the two default tools for older runs)."""
    try:
        names = json.load(open(os.path.join(run_dir, "state.json"))).get("tools")
    except (OSError, json.JSONDecodeError):
        names = None
    return tuple(names) if names else DEFAULT_TOOLS


def audit_run(run_dir: str, *, allowed_tools: Iterable[str] | None = None, secrets: Iterable[str] = ()) -> Json:
    """Args:
    run_dir: the run folder.
    allowed_tools: the tool names the model may have used; default: the tools recorded in state.json.
    secrets: literal secrets that must appear nowhere in the folder."""
    issues: list[str] = []
    info: Json = {}
    if allowed_tools is None:
        allowed_tools = recorded_tools(run_dir)
    calls = _jsonl(os.path.join(run_dir, "tool_calls.jsonl"), issues)
    unknown = sorted({str(call.get("kind")) for call in calls} - KINDS)
    if unknown:
        issues.append(f"unknown record kinds in tool_calls.jsonl: {unknown}")
    # ledger vs requests
    ledger = json.load(open(os.path.join(run_dir, "ledger.json")))
    ok_fwd = [call for call in calls if call.get("kind") in CHARGED_KINDS and call.get("status") == "ok"]
    done = glob.glob(os.path.join(run_dir, "requests", "*.done.json"))
    info.update(passes=ledger["used"], forward_ok=len(ok_fwd), done_files=len(done))
    if not (ledger["used"] == len(ok_fwd) == len(done) == len(ledger["committed"])):
        issues.append(
            f"ledger ({ledger['used']}), forward records ({len(ok_fwd)}), result files ({len(done)}) and committed "
            "list "
            f"({len(ledger['committed'])}) disagree"
        )
    if [call["k"] for call in ledger["committed"]] != list(range(1, ledger["used"] + 1)):
        issues.append("committed pass numbers are not 1..n")
    if ledger["budget"] is not None and ledger["used"] > ledger["budget"]:
        issues.append("more passes than the budget")
    if ledger.get("pending"):
        issues.append("a pass is still pending (the run stopped mid-request)")
    # edit chain
    chain = _jsonl(os.path.join(run_dir, "edits", "chain.jsonl"), issues)
    if [call["seq"] for call in chain] != list(range(1, len(chain) + 1)):
        issues.append("edit chain sequence numbers are not continuous")
    state = (
        json.load(open(os.path.join(run_dir, "state.json")))
        if os.path.exists(os.path.join(run_dir, "state.json"))
        else {}
    )
    if chain and state.get("edit_hash") and chain[-1]["state_hash"] != state["edit_hash"]:
        issues.append("state.json edit_hash differs from the last chain record")
    man_p = os.path.join(run_dir, "final", "manifest.json")
    if os.path.exists(man_p):
        manifest = json.load(open(man_p))
        archive = np.load(os.path.join(run_dir, "final", "edit.npz"))
        recomputed = (
            hashlib.sha256(
                "".join(
                    f"{tensor['name']}:{stnp.sha256_bits(archive[tensor['key']])}\n"
                    for tensor in sorted(manifest["tensors"], key=lambda tensor: tensor["name"])
                ).encode()
            ).hexdigest()
            if manifest["tensors"]
            else hashlib.sha256(b"").hexdigest()
        )
        if recomputed != manifest["state_hash"]:
            issues.append("the exported tensors do not hash to the manifest's state_hash")
        if chain and chain[-1]["state_hash"] != manifest["state_hash"]:
            issues.append("the exported final edit differs from the last edit in the chain")
        info["final_edit_tensors"] = [tensor["name"] for tensor in manifest["tensors"]]
    # secrets
    hits = []
    for root, _, files in os.walk(run_dir):
        for file_name in files:
            file_path = os.path.join(root, file_name)
            if file_name.endswith(".npy") or file_name.endswith(".npz") or os.path.getsize(file_path) > 50_000_000:
                continue
            try:
                text = open(file_path, errors="ignore").read()
            except OSError:
                continue
            if SECRET.search(text) or any(secret and secret in text for secret in secrets):
                hits.append(os.path.relpath(file_path, run_dir))
    if hits:
        issues.append(f"a secret pattern appears in: {hits}")
    # event stream
    events = _jsonl(os.path.join(run_dir, "events.jsonl"), issues)
    events = [event for event in events if event.get("type") != "prompt"]  # prompts are ours, not the SDK stream
    if events:
        inits = [init_record for init_record in events if init_record.get("type") == "init"]
        used = tools_used(events)
        info["tools_used"] = used
        if not inits:
            issues.append("no init record in the event stream: the tool list was never checked")
        for init_record in inits:
            if sorted(init_record.get("tools", [])) != sorted(allowed_tools):
                issues.append(
                    f"the session's tool list was {init_record.get('tools')}, expected exactly {list(allowed_tools)}"
                )
        bad = [tool_name for tool_name in used if tool_name not in allowed_tools]
        if bad:
            issues.append(f"the model attempted tools outside the allowlist: {bad}")
        denied = [
            init_record
            for init_record in events
            if init_record.get("type") == "result" and init_record.get("permission_denials")
        ]
        info["permission_denials"] = sum(len(init_record["permission_denials"]) for init_record in denied)
    info.update(
        python_blocked=state.get("python_blocked"),
        refused=state.get("refused"),
        kernel_restarts=state.get("kernel_restarts"),
    )
    return {"ok": not issues, "issues": issues, "info": info}
