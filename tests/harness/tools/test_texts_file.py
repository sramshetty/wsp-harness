"""`texts` given as a path under /work: the path is untrusted (the sandbox writes /work). Each test says its pin."""

import json
import os

import pytest

from wsp.harness.tools import dispatch
from wsp.harness.tools import forward_pass as forward_pass_module

WHY = "I will read my texts from a file in the work folder and look at the log-probabilities it returns."


def request_with(texts):
    return {"type": "teacher_forced", "model": "original", "texts": texts, "return": {"token_logprobs": True}}


def ask(run_context, texts):
    return dispatch(run_context, "forward_pass", {"request": request_with(texts), "explanation": WHY}).text


@pytest.fixture
def work_dir(run_context):
    return os.path.join(run_context.dir, "work")


def test_texts_can_be_a_json_file_in_work(run_context, work_dir):
    # Pins: a /work file holding a list of strings is used as the texts, and the pass is charged as usual.
    json.dump(["1 + 1 = 2", "2 + 2 = 4"], open(os.path.join(work_dir, "texts.json"), "w"))
    result = ask(run_context, "/work/texts.json")
    assert not result.startswith("Refused") and run_context.ledger.used == 1


@pytest.mark.parametrize("path", ["/etc/passwd", "texts.json", "/work/../secret.json", "/workdir/texts.json"])
def test_a_path_outside_work_is_refused_free(run_context, work_dir, tmp_path, path):
    # Pins: only paths under /work/ and without escaping it are accepted; the refusal is free.
    json.dump(["leaked"], open(tmp_path / "secret.json", "w"))
    json.dump(["fine"], open(os.path.join(work_dir, "texts.json"), "w"))
    result = ask(run_context, path)
    assert result.startswith("Refused (free)") and run_context.ledger.used == 0 and "leaked" not in result


def test_a_symlink_that_leads_out_of_work_is_refused_and_its_content_not_shown(run_context, work_dir, tmp_path):
    # Pins: a symlink made in the sandbox that points at a host file is not followed; the file's text is never echoed.
    outside = tmp_path / "host_secret.txt"
    outside.write_text(json.dumps(["TOP SECRET CONTENT"]))  # valid texts: a followed link would be accepted
    os.symlink(outside, os.path.join(work_dir, "link.json"))
    result = ask(run_context, "/work/link.json")
    assert result.startswith("Refused (free)") and "TOP SECRET" not in result and run_context.ledger.used == 0


def test_a_missing_or_malformed_file_is_refused_without_echoing_content(run_context, work_dir):
    # Pins: a missing file, invalid JSON and a JSON value that is not a list of strings are each refused free.
    open(os.path.join(work_dir, "bad.json"), "w").write("not json SECRETWORD")
    json.dump({"a": 1}, open(os.path.join(work_dir, "obj.json"), "w"))
    for path in ("/work/missing.json", "/work/bad.json", "/work/obj.json"):
        result = ask(run_context, path)
        assert result.startswith("Refused (free)") and "SECRETWORD" not in result
    assert run_context.ledger.used == 0


def test_an_oversized_file_is_refused_before_it_is_read(run_context, work_dir, monkeypatch):
    # Pins: the size cap applies to the file on disk.
    monkeypatch.setattr(forward_pass_module, "MAX_TEXTS_FILE_BYTES", 10)
    json.dump(["x" * 100], open(os.path.join(work_dir, "big.json"), "w"))
    assert "larger than" in ask(run_context, "/work/big.json")
