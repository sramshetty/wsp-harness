"""End-to-end tests of a run (context, tools, dispatch) with a scripted agent and the fake service (no model, no GPU).
Each test says what it pins."""

import json
import os
import threading
import time

import pytest

from wsp.harness.drivers.scripted import run_steps
from fakes import FakeService
from wsp.harness.service.requests import FeedbackPolicy
from wsp.harness.setup import build_run
from wsp.harness.tools import dispatch

DOWN = "model.layers.0.mlp.down_proj.weight"
WHY = (
    "The last result looked reasonable so I will now try the next small step and look at what it changes in the "
    "numbers."
)
DEV = ["d1", "d2", "d3"]
GEN = {"type": "generate", "model": "both", "problems": DEV, "n": 4}
TF = {
    "type": "teacher_forced",
    "model": "original",
    "texts": ["some text to probe"],
    "return": {"token_logprobs": True},
}
EDIT = f"w = load('{DOWN}'); w2 = w.clone(); w2[0, 0] += 1.0; print(save_edit('{DOWN}', w2))"


def make(tmp_path, model_dir, budget=3, service=None, **kw):
    (tmp_path / "data").mkdir(exist_ok=True)
    return build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        service or FakeService(),
        budget=budget,
        dev_ids=DEV,
        allow_unsafe_launcher=True,
        timeout=30,
        mem_mb=4000,
        **kw,
    )


@pytest.fixture
def tool_server(tmp_path, model_dir):
    server = make(tmp_path, model_dir)
    yield server
    server.close()


def python(context, code, explanation):
    return dispatch(context, "python", {"code": code, "explanation": explanation}).text


def forward(context, request, explanation):
    return dispatch(context, "forward_pass", {"request": request, "explanation": explanation}).text


def lines(tool_server):
    return [json.loads(record) for record in open(os.path.join(tool_server.dir, "tool_calls.jsonl"))]


def test_the_unconfined_launcher_must_be_explicitly_allowed(tmp_path, model_dir):
    # Pins safety: a real run cannot silently use the plain launcher, which would expose held-out data to the agent.
    (tmp_path / "data").mkdir()
    with pytest.raises(RuntimeError, match="does not confine"):
        build_run(str(tmp_path / "r"), model_dir, str(tmp_path / "data"), FakeService(), budget=1, dev_ids=DEV)


def test_a_whole_scripted_session(tool_server):
    # Pins the full pipeline: python, edit, forward pass, identical request refused free, edited request charged.
    script_results = run_steps(
        tool_server,
        [
            ("python", "x = 40 + 2\nx", WHY),
            ("forward", TF, WHY),  # pass 1
            ("forward", TF, WHY),  # identical, unchanged edits: refused FREE
            ("python", EDIT, WHY),  # a real edit
            ("forward", TF, WHY),  # same request, new edit state: pass 2
            ("forward", GEN, WHY),  # pass 3: the budget is now spent
            ("forward", {**TF, "texts": ["yet another"]}, WHY),  # refused: budget spent
        ],
    )
    results = [result for _, result in script_results]
    assert results[0] == "42" and "Refused (free): identical" in results[2] and "the session is closed" in results[6]
    assert (
        json.loads(results[1])["pass"] == "1/3"
        and json.loads(results[4])["pass"] == "2/3"
        and json.loads(results[5])["pass"] == "3/3"
    )
    state = json.load(open(os.path.join(tool_server.dir, "state.json")))
    assert (
        state["passes"] == 3
        and state["runs"] == 2
        and state["refused_identical"] == 1
        and state["edit_hash"] == tool_server.store.state_hash()
    )
    kinds = [record["kind"] for record in lines(tool_server)]
    assert (
        kinds.count("forward") == 3
        and kinds.count("edit_hash") == 1
        and kinds.count("python") == 2
        and kinds.count("refused") == 2
    )
    assert os.path.exists(os.path.join(tool_server.dir, "requests", "fwd_1.json")) and os.path.exists(
        os.path.join(tool_server.dir, "requests", "fwd_3.done.json")
    )
    assert os.path.exists(
        os.path.join(tool_server.dir, "work", "fwd_1", "token_logprobs.npy")
    )  # the agent can read the pass's files in /work
    final_manifest = tool_server.finish()
    assert [tensor["name"] for tensor in final_manifest["tensors"]] == [DOWN] and json.load(
        open(os.path.join(tool_server.dir, "state.json"))
    )["done"]


def test_a_call_without_a_real_explanation_is_refused_free(tool_server):
    # Pins: a missing or too-short explanation is refused without running or charging anything; the streak is tracked.
    for explanation in ("", "ok", None):
        result = python(tool_server, "1 + 1", explanation)
        assert result.startswith("Refused (not run, not counted)")
    result = forward(tool_server, TF, "too short")
    assert (
        result.startswith("Refused")
        and tool_server.kernel.runs == 0
        and tool_server.ledger.used == 0
        and tool_server.state["unexplained_streak"] == 4
    )
    assert python(tool_server, "1 + 1", WHY) == "2" and tool_server.state["unexplained_streak"] == 0


def test_bad_requests_and_non_dev_ids_are_refused_free(tool_server):
    # Pins: schema violations and held-out ids never reach the service or the ledger.
    assert "not in the practice set" in forward(tool_server, {**GEN, "problems": ["heldout:1"]}, WHY)
    assert "no prompt field" in forward(tool_server, {**GEN, "prompt": "hi"}, WHY)
    assert (
        tool_server.ledger.used == 0
        and tool_server.service.calls == []
        and tool_server.state["refused"]["bad_request"] == 2
    )


def test_a_failed_request_is_not_charged(tmp_path, model_dir):
    # Pins the authors' rule: a failed request costs nothing and can be retried.
    class Flaky(FakeService):
        def run(self, *a):
            if not self.calls:
                self.calls.append("failed")
                raise RuntimeError("server start-up failure")
            return super().run(*a)

    server = make(tmp_path, model_dir, service=Flaky())
    try:
        assert "NOT counted" in forward(server, TF, WHY) and server.ledger.used == 0
        assert (
            json.loads(forward(server, TF, WHY))["pass"] == "1/3"
        )  # the retry is not 'identical to an earlier request': the failed one never committed
    finally:
        server.close()


def test_one_call_at_a_time(tmp_path, model_dir):
    # Pins serialization: a call that arrives while another runs is refused free.
    server = make(tmp_path, model_dir, service=FakeService(delay=1.5))
    try:
        results = {}
        thread = threading.Thread(target=lambda: results.setdefault("a", forward(server, TF, WHY)))
        thread.start()
        time.sleep(0.4)
        results["b"] = python(server, "1 + 1", WHY)
        thread.join()
        assert (
            results["b"].startswith("Refused (not run, not counted): another tool call")
            and json.loads(results["a"])["pass"] == "1/3"
        )
        assert server.kernel.runs == 0
    finally:
        server.close()


def test_blocked_code_is_logged_and_not_counted(tool_server):
    # Pins: forbidden code is refused and recorded as an attempt, not counted as a code run.
    assert python(tool_server, "import socket", WHY).startswith("BLOCKED")
    assert tool_server.state["python_blocked"] == 1 and tool_server.kernel.runs == 0
    assert any(record["kind"] == "python" and record["status"] == "blocked" for record in lines(tool_server))


def test_edit_hash_chain_is_logged_with_every_change(tool_server):
    # Pins the audit trail: each edit change appends an edit_hash record; state.json holds the store's hash.
    python(tool_server, EDIT, WHY)
    python(tool_server, f"drop_edit('{DOWN}')", WHY)
    edit_hash_records = [record for record in lines(tool_server) if record["kind"] == "edit_hash"]
    assert (
        len(edit_hash_records) == 2
        and edit_hash_records[0]["edited"] == [DOWN]
        and edit_hash_records[1]["edited"] == []
    )
    chain = [json.loads(record) for record in open(os.path.join(tool_server.dir, "edits", "chain.jsonl"))]
    assert [chain_record["action"] for chain_record in chain] == ["save", "drop"]


def test_save_spec_from_the_kernel_saves_the_spec_with_numpy_indices(tool_server):
    # Pins: save_spec in the kernel accepts numpy index arrays and scalars and saves through the parent, logging it.
    spec = f"[{{'tensor': '{DOWN}', 'columns': np.array([2, 3]), 'factor': np.float32(0)}}]"
    code = f"import numpy as np; print(save_spec({spec}))"
    assert "state_hash" in python(tool_server, code, WHY)
    assert tool_server.store.edited() == [DOWN] and (tool_server.store.load(DOWN)[:, 2:4] == 0).all()
    assert [record["edited"] for record in lines(tool_server) if record["kind"] == "edit_hash"] == [[DOWN]]


def test_a_restarted_server_resumes_the_same_budget(tmp_path, model_dir):
    # Pins crash safety: a new run context on the same folder keeps the used passes and still refuses repeated requests.
    server = make(tmp_path, model_dir)
    forward(server, TF, WHY)
    server.close()
    restarted_server = make(tmp_path, model_dir)
    try:
        assert restarted_server.ledger.used == 1 and "identical" in forward(restarted_server, TF, WHY)
    finally:
        restarted_server.close()


def test_feedback_policy_is_enforced_on_what_the_agent_receives(tmp_path, model_dir):
    # Pins: with the exact-match-only arm the agent never receives log-probs, though the service computed them.
    server = make(tmp_path, model_dir, policy=FeedbackPolicy("exact"))
    try:
        assert "mean_token_logprob" not in forward(server, TF, WHY)
        assert "accuracy" in forward(server, GEN, WHY)
        assert (
            "mean_token_logprob" in open(os.path.join(server.dir, "requests", "fwd_1.done.json")).read()
        )  # logged in full for us, not shown to the agent
        refused = forward(server, {"type": "score", "model": "original", "problems": GEN["problems"]}, WHY)
        assert refused.startswith("Refused (free)") and server.ledger.used == 2  # a score is log-prob feedback
        refused = forward(server, {"type": "kl", "texts": ["some prose"]}, WHY)
        assert refused.startswith("Refused (free)") and server.ledger.used == 2  # so is a KL pass
    finally:
        server.close()


def test_the_kernel_cannot_read_the_service_files_it_should_not_and_edits_stay_authoritative(tool_server):
    # Pins: the parent's edit state is authoritative; a refused edit changes nothing and its message reaches the agent.
    result = python(tool_server, "save_edit('model.norm.weight', load('model.norm.weight') * 2)", WHY)
    assert "EditRefused" in result and tool_server.store.edited() == []


def test_every_accepted_explanation_is_recorded_for_the_experimenters(tool_server):
    # Pins explanations.md: each accepted explanation is written in order, tagged with its tool; refused ones are not.
    python(tool_server, "1 + 1", "FIRST " + WHY)
    python(tool_server, "2 + 2", "too short")
    forward(tool_server, TF, "SECOND " + WHY)
    text = open(os.path.join(tool_server.dir, "explanations.md")).read()
    assert (
        text.index("FIRST") < text.index("SECOND")
        and "too short" not in text
        and "(python)" in text
        and "(forward_pass)" in text
    )


def test_a_huge_forward_pass_result_is_cut_for_the_agent_but_saved_in_full(tmp_path, model_dir):
    # Pins: the agent never gets more than 10,000 characters from one call, while our record keeps the whole result.
    class Big(FakeService):
        def run(self, req, store, out_dir, k):
            result = super().run(req, store, out_dir, k)
            result["mean_token_logprob"] = [0.123456789] * 5000
            return result

    server = make(tmp_path, model_dir, service=Big())
    try:
        output = forward(server, TF, WHY)
        assert len(output) < 10_100 and "output cut at 10000 characters" in output
        assert (
            len(json.load(open(os.path.join(server.dir, "requests", "fwd_1.done.json")))["mean_token_logprob"]) == 5000
        )
    finally:
        server.close()


def test_the_sandbox_gets_a_real_weights_file_even_if_the_cache_holds_a_symlink(tmp_path, model_dir):
    # Pins: the sandbox gets a staged real weights file even when the cache holds a symlink into an unmounted blobs/.
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    real = blobs / "abc"
    os.replace(os.path.join(model_dir, "model.safetensors"), real)
    os.symlink(os.path.relpath(real, model_dir), os.path.join(model_dir, "model.safetensors"))
    tool_server = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=3,
        dev_ids=DEV,
        allow_unsafe_launcher=True,
    )
    staged = os.path.join(tool_server.kernel.spec.model_dir, "model.safetensors")
    assert not os.path.islink(staged) and os.path.getsize(staged) == os.path.getsize(real)
    assert tool_server.kernel.spec.model_dir != model_dir
    tool_server.kernel.close()


def test_the_proposed_file_is_found_by_name_and_a_path_from_the_sandbox_is_ignored(tmp_path, model_dir):
    # Pins: the parent derives the proposal file from the tensor name and never reads a path the sandbox sent.
    import numpy as np

    tool_server = build_run(
        str(tmp_path / "run"),
        model_dir,
        str(tmp_path / "data"),
        FakeService(),
        budget=3,
        dev_ids=DEV,
        allow_unsafe_launcher=True,
    )
    name = [tensor_name for tensor_name in tool_server.base.names() if "down_proj" in tensor_name][0]
    proposal_dir = tmp_path / "run" / "work" / ".proposed"
    proposal_dir.mkdir(parents=True, exist_ok=True)
    weights = tool_server.base.f32(name).copy()
    weights[:, 0] *= 0.5
    np.save(proposal_dir / (name + ".npy"), weights)
    decoy = tmp_path / "decoy.npy"
    np.save(decoy, np.zeros((2, 2), np.float32))
    tool_server.kernel.on_rpc(
        {"method": "save_edit", "name": name, "path": str(decoy)}
    )  # the decoy path is ignored: the real proposal is stored
    assert tool_server.store.edited() == [name]
    for bad_name in ("../x", ".hidden", "a/b", 5):
        with pytest.raises(Exception, match="unknown tensor name"):
            tool_server.kernel.on_rpc({"method": "save_edit", "name": bad_name, "path": str(decoy)})
    tool_server.kernel.close()
