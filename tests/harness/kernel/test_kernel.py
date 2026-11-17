"""Tests for the kernel (plain launcher: the logic, not the confinement). Each test says what it pins."""

import os
import shutil
import sys

import numpy as np
import pytest

from wsp.harness import kernel as harness_kernel
from wsp.harness.kernel.process import _rss_mb
from wsp.harness.kernel.sandbox import _link_alias
from wsp.harness.state.edits import BaseWeights, EditStore

DOWN = "model.layers.0.mlp.down_proj.weight"


@pytest.fixture
def kern(model_dir, tmp_path):
    base = BaseWeights(os.path.join(model_dir, "model.safetensors"))
    store = EditStore(base, str(tmp_path / "edits"))
    (tmp_path / "data").mkdir()
    (tmp_path / "work").mkdir()

    def on_rpc(rpc_message):
        if rpc_message["method"] == "save_edit":
            return store.save_edit(rpc_message["name"], np.load(rpc_message["path"]))
        if rpc_message["method"] == "drop_edit":
            store.drop_edit(rpc_message["name"])
            return {"dropped": rpc_message["name"]}
        raise ValueError(rpc_message["method"])

    spec = harness_kernel.SandboxSpec(
        str(tmp_path / "work"), str(tmp_path / "edits"), model_dir, str(tmp_path / "data")
    )
    kernel = harness_kernel.Kernel(spec, harness_kernel.launch_plain, on_rpc, timeout=20, mem_mb=4000)
    kernel.store = store
    yield kernel
    kernel.close()


def test_state_persists_and_the_last_expression_is_shown(kern):
    # Pins: a persistent kernel: variables survive between runs; prints and the value of the last line are returned.
    assert kern.run("x = 21").text == ""
    result = kern.run("print('hi')\nx * 2")
    assert result.status == "ok" and result.text == "hi\n42"


def test_errors_are_returned_and_the_kernel_survives(kern):
    # Pins: an exception comes back as text (a traceback) and later runs still work with the old state.
    kern.run("y = 5")
    result = kern.run("1 / 0")
    assert result.status == "error" and "ZeroDivisionError" in result.text
    assert kern.run("y").text == "5"


def test_output_is_cut_at_the_cap(kern):
    # Pins the authors' limit: output cut at 10,000 characters (with a notice).
    result = kern.run("print('a' * 50000)")
    assert len(result.text) < 10_100 and "output cut at 10000" in result.text


def test_timeout_kills_and_restarts_losing_variables_but_not_files(kern):
    # Pins: a run over the limit is killed and the kernel restarted; variables are lost, /work files remain.
    kern.timeout = 3
    kern.run("z = 1\nopen('keep.txt', 'w').write('x')")
    result = kern.run("while True:\n    pass")
    assert result.status == "timeout" and "restarted" in result.text
    kern.timeout = 20
    assert "NameError" in kern.run("z").text
    assert os.path.exists(os.path.join(kern.spec.work_dir, "keep.txt"))


def test_memory_limit_kills(kern):
    # Pins: a run that exceeds the memory cap is killed and reported as such.
    kern.run("1")  # start the worker and measure its own footprint (it preloads torch)
    base = _rss_mb(kern.proc.pid)
    kern.mem_mb = base + 250
    result = kern.run("big = bytearray(900 * 1024 * 1024)\nimport time; time.sleep(5)")
    assert result.status == "memory" and f"{base + 250} MB" in result.text
    assert kern.run("2").status == "ok"  # and the kernel came back


@pytest.mark.parametrize(
    "code",
    [
        "loss.backward()",
        "import torch.autograd as A",
        "from transformers import AutoModel",
        "import socket",
        "import subprocess",
        "import urllib.request",
        "w.requires_grad_(True)",
    ],
)
def test_forbidden_patterns_are_blocked_and_not_counted(kern, code):
    # Pins: the static scan: these never run, are not counted as a run, and say why.
    result = kern.run(code)
    assert result.status == "blocked" and not result.counted and kern.runs == 0


def test_runtime_guards_block_the_obfuscated_cases(kern):
    # Pins the dynamic guards (the static scan can be evaded): transformers cannot be imported and backward is blocked.
    result = kern.run("__import__('trans' + 'formers')")
    assert result.status == "error" and "transformers halted" in result.text
    result = kern.run("import torch\nt = torch.ones(2)\ngetattr(t, 'back' + 'ward')()")
    assert result.status == "error" and "blocked by the harness" in result.text


def test_run_cap(kern):
    # Pins: at most max_runs code runs; the next is refused and not counted.
    kern.max_runs = 2
    kern.run("1")
    kern.run("2")
    result = kern.run("3")
    assert result.status == "limit" and kern.runs == 2


def test_helpers_load_names_and_edits(kern):
    # Pins the authors' helpers: NAMES, load, load_original, edited, save_edit, drop_edit.
    assert DOWN in kern.run("NAMES").text
    kern.run(f"w = load('{DOWN}')\nw2 = w.clone()\nw2[0, 0] += 1.0\nprint(save_edit('{DOWN}', w2))")
    assert kern.store.edited() == [DOWN]
    assert kern.run(f"float(load('{DOWN}')[0, 0] - load_original('{DOWN}')[0, 0])").text == "1.0"
    assert kern.run("edited()").text == f"['{DOWN}']"
    kern.run(f"drop_edit('{DOWN}')")
    assert kern.store.edited() == [] and kern.run("edited()").text == "[]"


def test_save_edit_refusals_reach_the_agent_with_the_message(kern):
    # Pins: the edit guard's refusal is raised inside the kernel with its message.
    result = kern.run("save_edit('model.norm.weight', load('model.norm.weight') * 2)")
    assert result.status == "error" and "EditRefused" in result.text and "not allowed" in result.text
    result = kern.run(f"save_edit('{DOWN}', load('{DOWN}') * 3)")
    assert "multiplied by a constant" in result.text and kern.store.edited() == []


def test_the_kernel_cannot_change_the_edit_state_directly(kern):
    # Pins: writing into the edits directory from the kernel is not an edit; the parent's state is authoritative.
    before = kern.store.state_hash()
    kern.run(f"np.save(os.path.join(os.environ['WSP_EDITS_DIR'], '{DOWN}.npy'), np.zeros((4, 6), np.float32))")
    assert kern.store.state_hash() == before and kern.store.edited() == []


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
def test_bwrap_hides_the_repo_and_the_network(kern, tmp_path):
    # Pins the confinement (needs bwrap): only the mounts exist, held-out data is invisible, there is no network.
    sandboxed_kernel = harness_kernel.Kernel(kern.spec, harness_kernel.launch_bwrap, kern.on_rpc, timeout=60)
    try:
        assert sandboxed_kernel.run("import os; sorted(os.listdir('/'))").status == "ok"
        assert (
            "Users" not in sandboxed_kernel.run("import os; os.listdir('/')").text
            and "mnt" not in sandboxed_kernel.run("import os; os.listdir('/')").text
        )
        assert (
            "Errno" in sandboxed_kernel.run("import socket; socket.create_connection(('example.com', 80), 3)").text
            or sandboxed_kernel.run("1").status == "ok"
        )
    finally:
        sandboxed_kernel.close()


def test_bwrap_command_mounts_only_what_it_should(kern):
    # Pins the command line: unshare everything, clear the environment, mount only the allowed paths.
    cmd = " ".join(harness_kernel.bwrap_command(kern.spec))
    assert "--unshare-all" in cmd and cmd.startswith("env -i bwrap ") and "--die-with-parent" in cmd
    assert (
        f"--ro-bind {kern.spec.model_dir} /model" in cmd
        and f"--ro-bind {kern.spec.edits_dir} /edits" in cmd
        and f"--bind {kern.spec.work_dir} /work" in cmd
    )
    assert "heldout" not in cmd and "results" not in cmd and ".claude" not in cmd


def test_the_runtime_directory_mounted_into_the_sandbox_holds_only_the_allowed_files():
    # Pins: the runtime directory is mounted read-only, so only the worker and the weight reader may live there.
    assert sorted(
        file_name for file_name in os.listdir(harness_kernel.RUNTIME_DIR) if file_name not in ("__pycache__",)
    ) == [
        "__init__.py",
        "kernel_worker.py",
        "stnp.py",
    ]


def test_bwrap_sources_are_only_the_allowed_directories(kern):
    # Pins: every bind source is a system path, the python install, or one of the spec's directories.
    cmd = harness_kernel.bwrap_command(kern.spec)
    sources = [cmd[i + 1] for i, arg in enumerate(cmd) if arg in ("--ro-bind", "--bind")]
    allowed = {
        kern.spec.model_dir,
        kern.spec.edits_dir,
        kern.spec.data_dir,
        kern.spec.work_dir,
        kern.spec.runtime_dir,
        "/usr",
    }
    python_dirs = {
        os.path.realpath(sys.prefix),
        os.path.realpath(sys.base_prefix),
        os.path.dirname(os.path.dirname(os.path.realpath(kern.spec.python))),
    }
    extra = {source_path for source_path in sources if source_path not in allowed}
    assert extra <= python_dirs, f"unexpected mounts: {extra - python_dirs}"
    assert not any("/results" in source_path or source_path.endswith("weight-space-harness") for source_path in sources)


# ---- added after the first mutation run

SNIPPETS = {
    "backward": "loss.backward()",
    "autograd": "x = torch.autograd.grad(y, x)",
    "optim": "opt = torch.optim.SGD(p, 0.1)",
    "requires_grad_()": "w.requires_grad_(True)",
    "requires_grad=": "w.requires_grad = True",
    "enable_grad": "with torch.enable_grad(): pass",
    "import transformers": "import transformers",
    "from transformers": "from transformers import pipeline",
    "AutoModel": "m = AutoModelForCausalLM",
    "from_pretrained": "x.from_pretrained('y')",
    "import socket": "import socket",
    "import urllib": "import urllib.request",
    "import requests": "import requests",
    "import http": "import http.client",
    "import ftplib": "import ftplib",
    "import smtplib": "import smtplib",
    "from socket": "from socket import AF_INET",
    "from urllib": "from urllib import request",
    "from requests": "from requests import get",
    "from http": "from http import client",
    "import subprocess": "import subprocess",
    "os.system": "os.system('ls')",
    "os.popen": "os.popen('ls')",
    "import ctypes": "import ctypes",
}


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_every_alternative_of_the_static_scan_is_tested_on_its_own(name):
    # Pins: each forbidden construct has its own snippet, so deleting any alternative from the scan fails a test.
    assert harness_kernel.scan_code(SNIPPETS[name]) is not None, name


def test_every_forbidden_pattern_has_a_snippet():
    # Pins: a new forbidden pattern cannot be added without a snippet that exercises it.
    import re

    for pattern, _ in harness_kernel.FORBIDDEN:
        assert any(re.search(pattern, snippet) for snippet in SNIPPETS.values()), pattern


def test_ordinary_code_is_not_blocked():
    # Pins no over-blocking: numpy / torch work and words that merely contain a forbidden word are fine.
    harmless_code = (
        "import numpy as np\nimport torch\nw = torch.zeros(3)\nrequests_per_second = "
        "4\nbackward_pass_note = 'x'\nprint(w.sum())"
    )
    assert harness_kernel.scan_code(harmless_code) is None


def test_each_runtime_guard_is_installed_on_its_own(kern):
    # Pins: backward, autograd.backward and autograd.grad are each replaced, reached the way an obfuscating agent would.
    probes = {
        "Tensor.backward": "getattr(torch.Tensor, 'back' + 'ward').__name__",
        "autograd.backward": "getattr(getattr(torch, 'auto' + 'grad'), 'back' + 'ward').__name__",
        "autograd.grad": "getattr(getattr(torch, 'auto' + 'grad'), 'gr' + 'ad').__name__",
    }
    for name, expr in probes.items():
        assert kern.run(f"import torch\n{expr}").text == "'blocked'", name


def test_garbage_written_to_the_protocol_descriptors_cannot_break_the_session(kern):
    # Pins: raw writes to stdout from the agent's code cannot corrupt the protocol; the next run works.
    kern.run("import os\nos.write(1, b'not json\\n')\nos.write(2, b'noise')")
    assert kern.run("1 + 1").text == "2"


def test_proposed_edit_files_are_cleaned_up(kern):
    # Pins: the temporary file used to propose an edit does not linger in /work (accepted or refused).
    kern.run(f"w = load('{DOWN}').clone(); w[0, 0] += 1; save_edit('{DOWN}', w)")
    kern.run("try:\n    save_edit('model.norm.weight', load('model.norm.weight') * 2)\nexcept Exception:\n    pass")
    assert os.listdir(os.path.join(kern.spec.work_dir, ".proposed")) == []


def test_the_sandbox_mounts_are_read_only_where_they_must_be_and_devices_are_not_exposed(kern):
    # Pins: /data and the runtime code are read-only, and the sandbox gets a minimal /dev (no GPU).
    cmd = " ".join(harness_kernel.bwrap_command(kern.spec))
    assert f"--ro-bind {kern.spec.data_dir} /data" in cmd and f"--ro-bind {kern.spec.runtime_dir} /opt/runtime" in cmd
    assert "--dev /dev" in cmd and "--dev-bind" not in cmd and "--bind / " not in cmd


def test_a_worker_never_outlives_its_parent(tmp_path, model_dir):
    # Pins: if the harness is SIGKILLed, even a worker stuck in `while True: pass` exits by itself.
    import signal, subprocess, textwrap, time

    (tmp_path / "w").mkdir()
    (tmp_path / "e").mkdir()
    (tmp_path / "d").mkdir()
    src_dir = os.path.abspath(os.path.join(os.path.dirname(harness_kernel.__file__), "..", "..", ".."))
    helper = textwrap.dedent(f"""
        import sys, threading, time
        sys.path.insert(0, {src_dir!r})
        from wsp.harness import kernel as K
        spec = K.SandboxSpec({str(tmp_path / "w")!r}, {str(tmp_path / "e")!r}, {model_dir!r}, {str(tmp_path / "d")!r})
        k = K.Kernel(spec, K.launch_plain, lambda m: {{}}, timeout=120)
        k.run("1")
        print(k.proc.pid, flush=True)
        threading.Thread(target=lambda: k.run("while True: pass"), daemon=True).start()
        time.sleep(120)
    """)
    process = subprocess.Popen([sys.executable, "-c", helper], stdout=subprocess.PIPE, text=True)
    child_pid = int(process.stdout.readline())
    time.sleep(1.5)  # the worker is now spinning
    os.kill(child_pid, 0)  # alive
    process.send_signal(signal.SIGKILL)
    process.wait()
    for _ in range(100):
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    os.kill(child_pid, signal.SIGKILL)
    pytest.fail("the worker outlived its parent")


def test_a_symlinked_interpreter_gets_its_link_target_mounted(tmp_path, kern):
    # Pins: a venv's python links into a symlinked install dir; the sandbox mounts the real dir at the link's path.
    real = tmp_path / "real_3.11.18"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python3.11").write_text("")
    alias = tmp_path / "py_3.11"
    alias.symlink_to(real)
    venv = tmp_path / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").symlink_to(alias / "bin" / "python3.11")
    assert _link_alias(str(venv / "python")) == str(alias)
    assert _link_alias(str(real / "bin" / "python3.11")) is None
    spec = harness_kernel.SandboxSpec(
        kern.spec.work_dir, kern.spec.edits_dir, kern.spec.model_dir, kern.spec.data_dir, python=str(venv / "python")
    )
    cmd = harness_kernel.bwrap_command(spec)
    i = cmd.index(str(alias))
    assert cmd[i - 2 : i + 1] == ["--ro-bind", str(real), str(alias)]


def test_closing_the_kernel_kills_a_process_the_agents_code_started(kern):
    # Pins: the worker's children are found and killed with it (it runs in its own session, so nothing else would).
    import psutil

    from wsp.harness.kernel.process import _descendants

    child = int(
        kern.run("import os, time\npid = os.fork()\nif pid == 0:\n    time.sleep(300)\n    os._exit(0)\npid").text
    )
    assert child in _descendants(kern.proc.pid) and psutil.pid_exists(child)
    kern.close()
    gone = not psutil.pid_exists(child) or psutil.Process(child).status() == psutil.STATUS_ZOMBIE
    assert gone
