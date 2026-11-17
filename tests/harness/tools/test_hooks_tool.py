"""The hooks option of the forward-pass tool, with the fake service: enabling, file attachment, charging, dedupe."""

import json
import os

import numpy as np
import pytest
from fakes import FakeService

from wsp.harness.profile import ModelProfile
from wsp.harness.setup import build_run
from wsp.harness.tools import ForwardPassTool, PythonTool, dispatch

WHY = "x " * 20
TEXTS = ["1 + 2 = 3", "10 + 20 = 30"]
POSITIONS = {"from_end_of": "= ", "count": 2}


def make_run(tmp_path, model_dir, hooks):
    (tmp_path / "data").mkdir(exist_ok=True)
    profile = ModelProfile.gemma3_270m() if hooks else None
    return build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=5,
        dev_ids=["d1"],
        tools=[PythonTool(), ForwardPassTool(hooks_profile=profile)],
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
    )


@pytest.fixture
def hooks_run(tmp_path, model_dir):
    context = make_run(tmp_path, model_dir, hooks=True)
    yield context
    context.close()


def forward(context, **request):
    return dispatch(context, "forward_pass", {"explanation": WHY, "request": request}).text


def teacher_forced(context, **fields):
    return forward(context, type="teacher_forced", model="original", texts=TEXTS, **fields)


def write_values(context, name, array):
    work = os.path.join(context.dir, "work")
    os.makedirs(work, exist_ok=True)
    np.save(os.path.join(work, name), np.asarray(array, np.float32))


def test_without_the_option_hooks_are_refused_and_the_description_does_not_mention_them(tmp_path, model_dir):
    # Pins: the basic condition is unchanged: hooks are an unknown field, free, and not described.
    context = make_run(tmp_path, model_dir, hooks=False)
    try:
        text = teacher_forced(context, hooks=[{"point": "L3.attn_in", "action": "capture"}], positions=POSITIONS)
        assert text.startswith("Refused (free)") and "unknown field" in text and context.ledger.used == 0
        assert "HOOKS" not in ForwardPassTool().description
    finally:
        context.close()


def test_a_capture_is_one_model_call_and_reports_its_rows_and_files(hooks_run):
    # Pins: capture charges one call; the summary names the hook, its file and the number of rows.
    text = teacher_forced(
        hooks_run, hooks=[{"point": "L3.attn_in", "action": "capture"}], positions=POSITIONS, **{"return": {}}
    )
    result = json.loads(text)
    assert hooks_run.ledger.used == 1 and result["rows"] == 4
    assert result["hooks"][0]["file"] == "hook_0.npy" and "rows" in result["files"]
    folder = os.path.join(hooks_run.dir, "work", "fwd_1")
    assert np.load(os.path.join(folder, "rows.npy")).shape == (4, 2)


def test_the_description_lists_the_points_of_the_model():
    # Pins: with hooks enabled the tool text names the model's points and the actions.
    description = ForwardPassTool(hooks_profile=ModelProfile.gemma3_270m()).description
    for phrase in ("HOOKS", "attn_in", "from_end_of", "capture"):
        assert phrase in description


def test_a_values_file_is_found_under_work_and_two_files_with_different_content_are_not_identical(hooks_run):
    # Pins: the file hash is in the request, so changed content is a new call and the same content is refused free.
    write_values(hooks_run, "v.npy", np.zeros(FakeService.D_MODEL))
    hook = [{"point": "L3.attn_post", "action": "replace", "values": "/work/v.npy"}]
    assert "paired" not in teacher_forced(hooks_run, hooks=hook, positions=POSITIONS)
    assert hooks_run.ledger.used == 1
    repeated = teacher_forced(hooks_run, hooks=hook, positions=POSITIONS)
    assert repeated.startswith("Refused (free)") and hooks_run.ledger.used == 1
    write_values(hooks_run, "v.npy", np.ones(FakeService.D_MODEL))
    assert not teacher_forced(hooks_run, hooks=hook, positions=POSITIONS).startswith("Refused")
    assert hooks_run.ledger.used == 2


@pytest.mark.parametrize("path", ["/work/missing.npy", "/work/../outside.npy", "/work/sub/../../outside.npy"])
def test_a_values_path_that_is_missing_or_leaves_work_is_refused_free(hooks_run, path):
    # Pins: only existing files under /work are read; the refusal costs nothing.
    np.save(os.path.join(hooks_run.dir, "outside.npy"), np.zeros(FakeService.D_MODEL, np.float32))
    text = teacher_forced(
        hooks_run, hooks=[{"point": "L3.attn_post", "action": "add", "values": path}], positions=POSITIONS
    )
    assert text.startswith("Refused (free)") and hooks_run.ledger.used == 0


def test_a_symlink_out_of_work_is_refused(hooks_run):
    # Pins: the path is resolved after symlinks, so a link to a file outside /work does not escape.
    outside = os.path.join(hooks_run.dir, "outside.npy")
    np.save(outside, np.zeros(FakeService.D_MODEL, np.float32))
    os.makedirs(os.path.join(hooks_run.dir, "work"), exist_ok=True)
    os.symlink(outside, os.path.join(hooks_run.dir, "work", "link.npy"))
    text = teacher_forced(
        hooks_run, hooks=[{"point": "L3.attn_post", "action": "add", "values": "/work/link.npy"}], positions=POSITIONS
    )
    assert text.startswith("Refused (free)") and hooks_run.ledger.used == 0


def test_values_of_the_wrong_width_fail_without_charging(hooks_run):
    # Pins: a request the service cannot run is not counted against the budget.
    write_values(hooks_run, "wide.npy", np.zeros(FakeService.D_MODEL + 1))
    text = teacher_forced(
        hooks_run,
        hooks=[{"point": "L3.attn_post", "action": "add", "values": "/work/wide.npy"}],
        positions=POSITIONS,
    )
    assert "NOT counted" in text and hooks_run.ledger.used == 0


def test_a_host_path_supplied_by_the_agent_is_ignored(hooks_run):
    # Pins: values_file and values_sha256 are not accepted from the agent; only the tool sets them.
    text = teacher_forced(
        hooks_run,
        hooks=[{"point": "L3.attn_post", "action": "add", "values": "/work/v.npy", "values_file": "/etc/passwd"}],
        positions=POSITIONS,
    )
    assert text.startswith("Refused (free)") and "keys among" in text and hooks_run.ledger.used == 0


def test_the_prompt_section_describes_hooks_after_the_request_types():
    # Pins: the section is inserted after the forward-pass wording; a prompt without it is refused.
    from wsp.harness.interp.prompt import add_hooks_description

    basic = open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "prompts", "v1", "task.md")).read()
    extended = add_hooks_description(basic, ModelProfile.gemma3_270m())
    assert "(c) HOOKS" in extended and extended.index("(c) HOOKS") > extended.index("(b) TEACHER-FORCED")
    guided = add_hooks_description(basic, ModelProfile.gemma3_270m(), "NOTE ON HOOKS. a hint")
    assert guided.index("(c) HOOKS") < guided.index("NOTE ON HOOKS")
    assert "NOTE ON HOOKS" not in extended
    with pytest.raises(ValueError):
        add_hooks_description("no forward pass here", ModelProfile.gemma3_270m())


def test_a_values_file_over_the_size_cap_is_refused_free(hooks_run, monkeypatch):
    # Pins: a file larger than the cap is refused before it is read, at no cost.
    monkeypatch.setattr("wsp.harness.tools.utils.hooks.MAX_VALUES_FILE_BYTES", 10)
    write_values(hooks_run, "v.npy", np.zeros(FakeService.D_MODEL))
    text = teacher_forced(
        hooks_run, hooks=[{"point": "L3.attn_post", "action": "add", "values": "/work/v.npy"}], positions=POSITIONS
    )
    assert "larger than" in text and hooks_run.ledger.used == 0


def test_a_generation_request_with_hooks_goes_through_the_tool_with_its_values_file_attached(hooks_run):
    # Pins: generate takes hooks through the tool: charged once, the file's hash is in the saved request, paths checked.
    write_values(hooks_run, "steer.npy", np.zeros(FakeService.D_MODEL))
    request = {"type": "generate", "model": "both", "problems": ["d1"], "n": 1}
    hooks = [{"point": "L3.attn_post", "action": "add", "values": "/work/steer.npy"}]
    assert "paired" in forward(hooks_run, **request, hooks=hooks) and hooks_run.ledger.used == 1
    saved = json.load(open(os.path.join(hooks_run.dir, "requests", "fwd_1.json")))["request"]
    assert saved["positions"] == "generated" and len(saved["hooks"][0]["values_sha256"]) == 64
    missing = [{"point": "L3.attn_post", "action": "add", "values": "/work/none.npy"}]
    assert forward(hooks_run, **request, hooks=missing).startswith("Refused (free)") and hooks_run.ledger.used == 1
    captured = forward(hooks_run, **request, hooks=[{"point": "L3.attn_post", "action": "capture"}])
    assert "capture is not available" in captured and hooks_run.ledger.used == 1
