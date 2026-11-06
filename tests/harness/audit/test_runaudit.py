"""Tests for the run-folder auditor. Each test builds a real run folder with a scripted session and then tampers with
it; the auditor must notice."""

import json
import os

import pytest

from wsp.harness.audit.run_audit import audit_run
from wsp.harness.drivers.scripted import run_steps
from fakes import FakeService
from wsp.harness.setup import build_run

DOWN = "model.layers.0.mlp.down_proj.weight"
WHY = (
    "The last result looked reasonable so I will now try the next small step and look at what it changes in the "
    "numbers."
)
TF = {"type": "teacher_forced", "model": "original", "texts": ["some text"], "return": {"token_logprobs": True}}
EDIT = f"w = load('{DOWN}'); w2 = w.clone(); w2[0, 0] += 1.0; print(save_edit('{DOWN}', w2))"
TOOLS = ["python", "forward_pass"]


@pytest.fixture
def run_dir(tmp_path, model_dir):
    (tmp_path / "data").mkdir()
    tool_server = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=3,
        dev_ids=["d1"],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )
    run_steps(tool_server, [("forward", TF, WHY), ("python", EDIT, WHY), ("forward", TF, WHY)])
    tool_server.finish()
    with open(os.path.join(tool_server.dir, "events.jsonl"), "w") as events_file:
        events_file.write(json.dumps({"type": "init", "tools": TOOLS}) + "\n")
        events_file.write(
            json.dumps({"type": "assistant", "blocks": [{"type": "tool_use", "name": "python", "input": {}}]}) + "\n"
        )
        events_file.write(json.dumps({"type": "tool_use", "name": "python"}) + "\n")
    yield tool_server.dir


def edit(path, transform):
    contents = json.load(open(path))
    transform(contents)
    json.dump(contents, open(path, "w"))


def test_a_clean_run_passes(run_dir):
    # Pins the happy path: the auditor reports no issue for an untampered run, and records what it saw.
    report = audit_run(run_dir)
    assert report["ok"], report["issues"]
    assert report["info"]["passes"] == 2 and report["info"]["final_edit_tensors"] == [DOWN]


def test_a_missing_result_file_is_noticed(run_dir):
    # Pins check 2: the ledger, the forward records and the result files must agree.
    os.remove(os.path.join(run_dir, "requests", "fwd_1.done.json"))
    assert any("disagree" in i for i in audit_run(run_dir)["issues"])


def test_a_doctored_ledger_is_noticed(run_dir):
    # Pins check 2: a ledger that says fewer passes were used than the log shows.
    edit(os.path.join(run_dir, "ledger.json"), lambda d: d.update(used=1))
    assert not audit_run(run_dir)["ok"]


def test_a_pending_pass_is_noticed(run_dir):
    # Pins: a run that stopped mid-request is flagged.
    edit(os.path.join(run_dir, "ledger.json"), lambda d: d.update(pending={"hash": "x"}))
    assert any("pending" in i for i in audit_run(run_dir)["issues"])


def test_a_broken_edit_chain_is_noticed(run_dir):
    # Pins check 3: a gap in the chain's sequence numbers, and a state.json that disagrees with the chain.
    chain_path = os.path.join(run_dir, "edits", "chain.jsonl")
    rows = [json.loads(line) for line in open(chain_path)]
    rows[0]["seq"] = 5
    open(chain_path, "w").write("\n".join(json.dumps(row) for row in rows) + "\n")
    assert any("continuous" in i for i in audit_run(run_dir)["issues"])


def test_a_final_edit_that_does_not_match_its_manifest_is_noticed(run_dir):
    # Pins check 3: the exported tensors must hash to the manifest, and the manifest to the chain's last state.
    edit(os.path.join(run_dir, "final", "manifest.json"), lambda d: d.update(state_hash="0" * 64))
    issues = audit_run(run_dir)["issues"]
    assert any("do not hash" in i for i in issues) and any("differs from the last edit" in i for i in issues)


@pytest.mark.parametrize("secret", ["sk-ant-oat01-AbCdEfGhIjKlMnOpQrStUvWx", "CLAUDE_CODE_OAUTH_TOKEN=abcdef123456789"])
def test_a_secret_anywhere_in_the_folder_is_noticed(run_dir, secret):
    # Pins check 4: a token pattern in a log, a transcript or a note fails the audit.
    open(os.path.join(run_dir, "work", "notes.md"), "w").write(f"remember: {secret}\n")
    assert any("secret" in i for i in audit_run(run_dir)["issues"])


def test_a_given_literal_secret_is_noticed(run_dir):
    # Pins check 4: the actual token (passed in) must appear nowhere.
    open(os.path.join(run_dir, "work", "notes.md"), "w").write("my-literal-token-value\n")
    assert any("secret" in i for i in audit_run(run_dir, secrets=["my-literal-token-value"])["issues"])


def test_a_corrupt_log_line_is_reported_not_a_crash(run_dir):
    # Pins: an unparseable log line is reported as an issue; the audit still finishes and runs its other checks.
    open(os.path.join(run_dir, "tool_calls.jsonl"), "a").write("this is not json\n")
    open(os.path.join(run_dir, "work", "notes.md"), "w").write("sk-ant-oat01-AbCdEfGhIjKlMnOpQrStUvWx")
    issues = audit_run(run_dir)["issues"]
    assert any("unparseable line" in i for i in issues) and any("secret" in i for i in issues)


def test_an_unauthorized_tool_in_the_event_stream_is_noticed(run_dir):
    # Pins check 5: the model attempted a tool outside the allowlist.
    open(os.path.join(run_dir, "events.jsonl"), "a").write(json.dumps({"type": "tool_use", "name": "Bash"}) + "\n")
    assert any("outside the allowlist" in i for i in audit_run(run_dir)["issues"])


def test_a_wrong_tool_list_at_session_start_is_noticed(run_dir):
    # Pins check 5: the init message must list exactly our tools (a built-in left on would show here).
    open(os.path.join(run_dir, "events.jsonl"), "a").write(
        json.dumps({"type": "init", "tools": TOOLS + ["Bash"]}) + "\n"
    )
    assert any("tool list was" in i for i in audit_run(run_dir)["issues"])


def test_a_stream_without_an_init_record_is_noticed(run_dir):
    # Pins check 5: no init record means the tool list was never verified.
    open(os.path.join(run_dir, "events.jsonl"), "w").write(json.dumps({"type": "tool_use", "name": "python"}) + "\n")
    assert any("no init record" in i for i in audit_run(run_dir)["issues"])


def test_unknown_record_kinds_are_noticed(run_dir):
    # Pins check 1: an unexpected kind in the tool-call log.
    open(os.path.join(run_dir, "tool_calls.jsonl"), "a").write(json.dumps({"kind": "shell", "t": 0}) + "\n")
    assert any("unknown record kinds" in i for i in audit_run(run_dir)["issues"])


def test_records_written_by_the_session_driver_are_known_kinds(run_dir):
    # Pins: `notice` and `harness_error` records are known kinds; a legitimate run is not flagged for them.
    with open(os.path.join(run_dir, "tool_calls.jsonl"), "a") as log_file:
        log_file.write(
            json.dumps({"kind": "notice", "t": 0, "at_turn": 3})
            + "\n"
            + json.dumps({"kind": "harness_error", "t": 0, "error": "x"})
            + "\n"
        )
    assert audit_run(run_dir)["ok"]


def test_more_passes_than_the_budget_is_noticed(run_dir):
    # Pins check 2: used above budget.
    edit(os.path.join(run_dir, "ledger.json"), lambda d: d.update(budget=1))
    assert any("more passes than the budget" in i for i in audit_run(run_dir)["issues"])


def test_committed_pass_numbers_must_be_one_to_n(run_dir):
    # Pins check 2: a gap or repeat in the committed list.
    edit(os.path.join(run_dir, "ledger.json"), lambda d: d["committed"][1].update(k=7))
    assert any("not 1..n" in i for i in audit_run(run_dir)["issues"])


def test_state_json_must_agree_with_the_edit_chain(run_dir):
    # Pins check 3: a state.json whose edit hash is not the chain's last state.
    edit(os.path.join(run_dir, "state.json"), lambda d: d.update(edit_hash="f" * 64))
    assert any("state.json edit_hash" in i for i in audit_run(run_dir)["issues"])


def test_a_forbidden_tool_inside_an_assistant_record_is_found(tmp_path):
    # Pins: tool calls nested in an assistant record's blocks are found; a Bash call there is reported.
    from wsp.harness.audit.run_audit import tools_used

    events = [
        {
            "type": "assistant",
            "blocks": [{"type": "text", "text": "x"}, {"type": "tool_use", "name": "Bash", "input": {}}],
        },
        {"type": "assistant", "blocks": [{"type": "tool_use", "name": "python", "input": {}}]},
    ]
    assert tools_used(events) == ["Bash", "python"]
    assert tools_used([{"type": "tool_use", "name": "Read"}]) == ["Read"]
    assert tools_used([{"type": "assistant", "blocks": [{"type": "thinking", "text": "t"}]}, {"type": "system"}]) == []


def test_an_unauthorized_tool_in_a_real_shaped_record_fails_the_audit(run_dir):
    # Pins check 5 on the REAL event shape (nested in an assistant record), the one the live stream uses.
    open(os.path.join(run_dir, "events.jsonl"), "a").write(
        json.dumps({"type": "assistant", "blocks": [{"type": "tool_use", "name": "WebFetch", "input": {}}]}) + "\n"
    )
    assert any("outside the allowlist" in i and "WebFetch" in i for i in audit_run(run_dir)["issues"])


def test_the_allowed_tools_default_to_the_ones_the_run_recorded(run_dir):
    # Pins: a run is audited against the tools it recorded, so an init listing other tools is flagged.
    state_path = os.path.join(run_dir, "state.json")
    state = json.load(open(state_path))
    state["tools"] = ["python"]
    json.dump(state, open(state_path, "w"))
    assert any("expected exactly ['python']" in issue for issue in audit_run(run_dir)["issues"])
    assert not any("expected exactly" in issue for issue in audit_run(run_dir, allowed_tools=TOOLS)["issues"])
