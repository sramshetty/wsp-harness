"""Batch plans (one command per run) and the table of results over run folders."""

import json

import pytest

from wsp.harness import batch


def write_plan(tmp_path, plan):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return str(path)


def test_a_run_of_a_plan_becomes_one_command_line_with_defaults_overridden(tmp_path):
    # Pins: true is a bare flag, false or null is left out, a list gives several values; the run overrides defaults.
    run = {"name": "r1", "script": "agent", "args": {"budget": 40, "hooks": True, "lora": False, "effort": None}}
    defaults = {"agent": {"budget": 60, "max_turns": 300}, "control": {"rank": 8}}
    assert batch.command_for(run, "/runs", defaults, "scripts") == [
        "scripts/run_agent.py",
        "--run-dir",
        "/runs/r1",
        "--budget",
        "40",
        "--max-turns",
        "300",
        "--hooks",
    ]
    control = {"name": "c1", "script": "control", "args": {"layers": [10, 12]}}
    assert batch.command_for(control, "/runs", defaults)[3:] == ["--rank", "8", "--layers", "10", "12"]


@pytest.mark.parametrize(
    "plan,pattern",
    [
        ({"root": "x", "runs": []}, "non-empty"),
        ({"runs": [{"name": "a", "script": "agent"}]}, "root"),
        ({"root": "x", "runs": [{"name": "../a", "script": "agent"}]}, "letters"),
        ({"root": "x", "runs": [{"name": "a", "script": "shell"}]}, "script"),
        ({"root": "x", "runs": [{"name": "a", "script": "agent", "args": ["--x"]}]}, "object"),
        ({"root": "x", "runs": [{"name": "a", "script": "agent"}, {"name": "a", "script": "control"}]}, "unique"),
    ],
)
def test_a_malformed_plan_is_refused(tmp_path, plan, pattern):
    # Pins: a plan cannot name a folder outside its root, an unknown script, or the same run twice.
    with pytest.raises(ValueError, match=pattern):
        batch.load_plan(write_plan(tmp_path, plan))


def paired(diff, se=0.006, up=30, down=10):
    return {"exact": {"n": 100, "orig": 0.5, "edited": 0.5 + diff, "diff": diff, "se": se, "up": up, "down": down}}


def make_run(root, name, meta, evaluation=None, ledger=None):
    (root / name / "run").mkdir(parents=True)
    (root / name / "run_meta.json").write_text(json.dumps(meta))
    if evaluation is not None:
        (root / name / "run" / "evaluation.json").write_text(json.dumps(evaluation))
    if ledger is not None:
        (root / name / "run" / "ledger.json").write_text(json.dumps(ledger))


def test_the_summary_has_one_row_per_run_folder_with_gains_in_points(tmp_path):
    # Pins: finished, unevaluated and non-run folders; gains are edited minus original in points; conditions from flags.
    evaluation = {
        "splits": {"heldout": paired(0.0273), "dev_package": paired(0.032), "transfer_t1": paired(-0.01)},
        "winners_curse": {"agent_best_paired_gain": {"k": 3, "diff": 0.041, "se": 0.01}},
        "collateral": {"kl": {"mean": 0.00883, "max_text": 0.04}},
    }
    make_run(
        tmp_path,
        "b_agent",
        {
            "args": {"model": "claude-haiku-5-5", "task": "task", "hooks": True, "lora": True},
            "finished": "now",
            "final_edit_tensors": ["a", "b"],
        },
        evaluation,
        {"used": 12, "budget": 60},
    )
    make_run(tmp_path, "a_control", {"args": {"rank": 64}, "driver": "scripts/run_control.py (no agent)"})
    (tmp_path / "notes").mkdir()
    (tmp_path / "summary.md").write_text("old")
    rows = batch.summarize(str(tmp_path))
    assert [row["name"] for row in rows] == ["a_control", "b_agent"]
    control, agent = rows
    assert control["driver"] == "control" and control["heldout"] is None and not control["finished"]
    assert agent["driver"] == "claude-haiku-5-5" and agent["condition"] == "hooks+lora" and agent["finished"]
    assert (agent["heldout"], agent["heldout_se"], agent["fixed"], agent["broken"]) == (2.73, 0.6, 30, 10)
    assert agent["transfer_t1"] == -1.0 and agent["transfer_t2"] is None and agent["agent_best"] == 4.1
    assert (agent["passes"], agent["budget"], agent["tensors"], agent["collateral_kl"]) == (12, 60, 2, 0.0088)


def test_the_markdown_table_has_a_row_per_run_and_dashes_for_missing_numbers(tmp_path):
    # Pins: signed gains, an unsigned standard error, and a dash where a run has no number.
    make_run(tmp_path, "r1", {"args": {"model": "m"}}, {"splits": {"heldout": paired(0.0273)}}, {"used": 3})
    make_run(tmp_path, "r2", {"args": {"model": "m"}})
    lines = batch.markdown(batch.summarize(str(tmp_path))).strip().split("\n")
    assert len(lines) == 4 and lines[0].startswith("| run | driver |")
    assert "| +2.73 | 0.60 | 30 | 10 |" in lines[2] and "| - | - | - | - |" in lines[3]
