"""Running a list of runs one after another and collecting their results into one table.

A plan is a JSON file:

    {"root": "~/wsp_runs/batch1",
     "defaults": {"agent": {"budget": 60, "max_turns": 300, "api_key_file": true}, "control": {}},
     "runs": [{"name": "control_rank64", "script": "control", "args": {"rank": 64}},
              {"name": "haiku_recipe", "script": "agent", "args": {"model": "claude-haiku-5-5", "hooks": true}}]}

Each run becomes one command line of scripts/run_agent.py or scripts/run_control.py with `--run-dir <root>/<name>`;
an argument set to true is a bare flag, to false or null is left out, a list gives several values. Runs go one at a
time (they share the GPU); a run whose folder exists is skipped, so an interrupted batch can be restarted.
`summarize` reads what every run folder under a root holds, whether a batch made it or not."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from wsp.types import Json

SCRIPTS = {"agent": "run_agent.py", "control": "run_control.py"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
CONDITION_FLAGS = ("hooks", "lora", "interp", "lora_required", "start_edit")


def load_plan(path: str) -> Json:
    """Read and check a plan file.

    Raises:
        ValueError: no runs, a repeated or unsafe name, or an unknown script.
    """
    plan = json.load(open(os.path.expanduser(path)))
    runs = plan.get("runs")
    if not isinstance(plan.get("root"), str) or not isinstance(runs, list) or not runs:
        raise ValueError('a plan needs "root" (a folder) and "runs" (a non-empty list)')
    names = [run.get("name") for run in runs]
    for run in runs:
        if not isinstance(run.get("name"), str) or not NAME.fullmatch(run["name"]):
            raise ValueError(f"run name {run.get('name')!r} must be letters, digits, '.', '_' or '-'")
        if run.get("script") not in SCRIPTS:
            raise ValueError(f'run {run["name"]}: "script" must be one of {sorted(SCRIPTS)}')
        if not isinstance(run.get("args", {}), dict):
            raise ValueError(f'run {run["name"]}: "args" must be an object')
    if len(set(names)) != len(names):
        raise ValueError("run names must be unique")
    return plan


def command_for(run: Json, root: str, defaults: Json | None = None, scripts_dir: str = "scripts") -> list[str]:
    """The argument list (after the interpreter) that carries out one run of a plan."""
    arguments = {**(defaults or {}).get(run["script"], {}), **run.get("args", {})}
    command = [os.path.join(scripts_dir, SCRIPTS[run["script"]]), "--run-dir", os.path.join(root, run["name"])]
    for name, value in arguments.items():
        flag = "--" + name.replace("_", "-")
        if value is None or value is False:
            continue
        if value is True:
            command.append(flag)
        elif isinstance(value, list):
            command += [flag, *(str(entry) for entry in value)]
        else:
            command += [flag, str(value)]
    return command


def _load(path: str) -> Any:
    try:
        return json.load(open(path))
    except (OSError, json.JSONDecodeError):
        return None


def _points(paired: Json | None) -> tuple[float | None, float | None]:
    if not paired:
        return None, None
    return round(100 * paired["diff"], 2), (round(100 * paired["se"], 2) if paired.get("se") is not None else None)


def summarize_run(run_dir: str) -> Json | None:
    """One row for a run folder, or None if it is not one (no run_meta.json). Missing parts are None, so an unfinished
    or unevaluated run still shows up."""
    meta = _load(os.path.join(run_dir, "run_meta.json"))
    if meta is None:
        return None
    arguments = meta.get("args", {})
    evaluation = _load(os.path.join(run_dir, "run", "evaluation.json")) or {}
    ledger = _load(os.path.join(run_dir, "run", "ledger.json")) or {}
    splits = evaluation.get("splits", {})
    row: Json = {
        "name": os.path.basename(os.path.normpath(run_dir)),
        "driver": "control" if "driver" in meta else arguments.get("model"),
        "task": arguments.get("task"),
        "condition": "+".join(flag for flag in CONDITION_FLAGS if arguments.get(flag)) or "basic",
        "passes": ledger.get("used"),
        "budget": ledger.get("budget"),
        "tensors": len(meta["final_edit_tensors"]) if "final_edit_tensors" in meta else None,
        "finished": "finished" in meta,
    }
    for split in ("heldout", "dev_package", "transfer_t1", "transfer_t2"):
        row[split], row[f"{split}_se"] = _points((splits.get(split) or {}).get("exact"))
    held = (splits.get("heldout") or {}).get("exact") or {}
    row["fixed"], row["broken"] = held.get("up"), held.get("down")
    best = (evaluation.get("winners_curse") or {}).get("agent_best_paired_gain")
    row["agent_best"] = round(100 * best["diff"], 2) if best else None
    collateral = evaluation.get("collateral") or {}
    row["collateral_kl"] = round(collateral["kl"]["mean"], 4) if collateral else None
    return row


def summarize(root: str) -> list[Json]:
    """Rows for every run folder directly under `root`, sorted by name."""
    root = os.path.expanduser(root)
    rows = [summarize_run(os.path.join(root, name)) for name in sorted(os.listdir(root))]
    return [row for row in rows if row is not None]


COLUMNS = (
    ("name", "run"),
    ("driver", "driver"),
    ("condition", "condition"),
    ("passes", "passes"),
    ("tensors", "tensors"),
    ("heldout", "held-out"),
    ("heldout_se", "SE"),
    ("fixed", "fixed"),
    ("broken", "broken"),
    ("transfer_t1", "T1"),
    ("transfer_t2", "T2"),
    ("agent_best", "agent's best"),
    ("collateral_kl", "KL"),
)


def markdown(rows: list[Json]) -> str:
    """The rows as a Markdown table (gains in points, edited minus original; a dash where a run has no number)."""
    show = lambda value: "-" if value is None else (f"{value:+.2f}" if isinstance(value, float) else str(value))
    lines = ["| " + " | ".join(title for _, title in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for row in rows:
        cells = [
            show(row[key]) if key != "collateral_kl" or row[key] is None else f"{row[key]:.4f}" for key, _ in COLUMNS
        ]
        cells[6] = cells[6].lstrip("+")  # a standard error has no sign
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
