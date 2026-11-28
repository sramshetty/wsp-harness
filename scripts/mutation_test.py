"""Targeted mutation testing of the harness's safety-critical code. Each mutant breaks ONE specific rule (an edit refusal, a ledger rule, a request cap, a sandbox
mount, a forbidden pattern, ...); the test suite must FAIL on it ("killed"). A mutant that survives is a gap in the tests, not in the harness: add a test, re-run.

    python scripts/mutation_test.py --check            # every mutant's `old` text must occur exactly once (no mutant is applied)
    python scripts/mutation_test.py                    # run all; writes results/harness_mutation/report.json and .md
    python scripts/mutation_test.py --only E1,K3       # run selected mutants
The original files are always restored (try/finally, and a backup copy is verified byte-for-byte at the end).
"""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
H = "src/wsp/harness/"
T = "tests/harness/"
BY_FILE = {
    H + "kernel/runtime/stnp.py": [T + "state/test_edits.py"],
    H + "state/edits.py": [T + "state/test_edits.py", T + "tools/test_lora.py", T + "state/test_specs.py"],
    H + "state/specs.py": [T + "state/test_specs.py", T + "test_run.py"],
    H + "state/ledger.py": [T + "state/test_ledger.py"],
    H + "service/requests.py": [T + "service/test_service.py", T + "test_run.py", T + "service/test_hooks.py"],
    H + "context.py": [T + "test_run.py", T + "tools/test_tools.py", T + "test_loop.py"],
    H + "tools/base.py": [T + "test_run.py", T + "tools/test_tools.py"],
    H + "tools/registry.py": [T + "tools/test_tools.py"],
    H + "tools/dispatch.py": [T + "test_run.py", T + "tools/test_tools.py", T + "test_loop.py"],
    H + "tools/python.py": [T + "test_run.py"],
    H + "tools/forward_pass.py": [
        T + "test_run.py",
        T + "test_loop.py",
        T + "tools/test_texts_file.py",
        T + "tools/test_scope_tools.py",
        T + "tools/test_hooks_tool.py",
    ],
    H + "tools/utils/charging.py": [T + "test_run.py", T + "tools/test_scope_tools.py", T + "tools/test_texts_file.py"],
    H + "tools/scope.py": [T + "tools/test_scope_tools.py"],
    H + "tools/lora.py": [T + "tools/test_lora.py"],
    H + "tools/utils/hooks.py": [T + "tools/test_hooks_tool.py"],
    H + "service/hooks.py": [T + "service/test_hooks.py"],
    H + "profile.py": [T + "test_profile.py"],
    H + "tools/utils/texts.py": [T + "tools/test_texts_file.py", T + "tools/test_screen_tool.py"],
    H + "tools/sae.py": [T + "tools/test_scope_tools.py"],
    H + "tools/transcoder.py": [T + "tools/test_scope_tools.py"],
    H + "interp/artifacts.py": [T + "tools/test_scope_tools.py"],
    H + "interp/prompt.py": [T + "tools/test_scope_tools.py", T + "tools/test_lora.py"],
    H + "setup/__init__.py": [T + "test_run.py", T + "tools/test_scope_tools.py", T + "test_profile.py"],
    H + "setup/staging.py": [T + "test_run.py"],
    H + "kernel/edit_bridge.py": [T + "kernel/test_edit_bridge.py", T + "test_run.py", T + "state/test_specs.py"],
    H + "kernel/process.py": [T + "kernel/test_kernel.py"],
    H + "kernel/sandbox.py": [T + "kernel/test_kernel.py"],
    H + "kernel/scan.py": [T + "kernel/test_kernel.py"],
    H + "kernel/runtime/kernel_worker.py": [T + "kernel/test_kernel.py", T + "test_run.py"],
    H + "audit/run_audit.py": [T + "audit/test_runaudit.py", T + "tools/test_lora.py"],
    H + "tools/__init__.py": [T + "tools/test_tools.py"],
    H + "setup/datapkg.py": [T + "setup/test_datapkg.py"],
    H + "loop.py": [T + "test_loop.py"],
    H + "drivers/claude_agent_sdk.py": [T + "drivers/test_claude_agent_sdk.py", T + "test_loop.py"],
    H + "service/hf.py": [T + "service/test_hf_service.py", T + "service/test_screen.py"],
    H + "service/screen.py": [T + "service/test_screen.py", T + "service/test_screen_greedy.py"],
    H + "tools/screen.py": [T + "tools/test_screen_tool.py"],
    H + "tools/attribute.py": [T + "tools/test_attribute_tool.py"],
    H + "service/attribute.py": [T + "service/test_attribute.py"],
    H + "evaluation/evaluator.py": [T + "service/test_hf_service.py"],
}

M = []  # (id, file, old, new, description)


def spans(source, old):
    """Where `old` occurs in `source`: exact matches, else matches that differ only in whitespace between tokens (the formatter re-wraps lines)."""
    exact = [x.span() for x in re.finditer(re.escape(old), source)]
    if exact:
        return exact
    flexible = r"\s*".join(re.escape(token) for token in old.split())
    return [x.span() for x in re.finditer(flexible, source)]


def mutate(source, old, new):
    ((start, end),) = spans(source, old)[:1]
    return source[:start] + new + source[end:]


def m(mutant_id, file_name, old, new, description):
    M.append((mutant_id, H + file_name, old, new, description))


# ---- bfloat16 rounding and hashing
m(
    "B1",
    "kernel/runtime/stnp.py",
    "(bits32 + 0x7FFF + ((bits32 >> 16) & 1))",
    "(bits32 + 0x7FFF)",
    "bfloat16 rounding loses round-half-to-even",
)
m(
    "B2",
    "kernel/runtime/stnp.py",
    "(((bits32 + 0x7FFF + ((bits32 >> 16) & 1)) >> 16) & 0xFFFF)",
    "((bits32 >> 16) & 0xFFFF)",
    "bfloat16 rounding becomes truncation",
)
m(
    "B3",
    "kernel/runtime/stnp.py",
    "np.ascontiguousarray(bits, dtype=np.uint16).tobytes()",
    "np.ascontiguousarray(bits, dtype=np.uint16).tobytes()[:-2]",
    "tensor hash ignores the last element",
)
# ---- edit guard
m(
    "E1",
    "state/edits.py",
    "        if name in self.protected:",
    "        if False:",
    "final norm / embedding / lm_head edits allowed",
)
m(
    "E2",
    "state/edits.py",
    '"lm_head.weight": "the output matrix (tied to the embedding)"',
    '"lm_head.weightX": "the output matrix (tied to the embedding)"',
    "lm_head not protected",
)
m(
    "E3",
    "state/edits.py",
    '"model.norm.weight": "the final norm"',
    '"model.normX.weight": "the final norm"',
    "final norm not protected",
)
m(
    "E4",
    "state/edits.py",
    '"model.embed_tokens.weight": "the embedding / output matrix (tied)"',
    '"model.embed_tokensX.weight": "the embedding / output matrix (tied)"',
    "embedding not protected",
)
m(
    "E5",
    "state/edits.py",
    "        if name not in self.base.names():",
    "        if False:",
    "unknown tensor names accepted",
)
m(
    "E6",
    "state/edits.py",
    "if tuple(edit_array.shape) != tuple(self.base.shape(name)):",
    "if False:",
    "shape changes accepted",
)
m("E7", "state/edits.py", "if not np.all(np.isfinite(edit_array)):", "if False:", "NaN/inf accepted")
m(
    "E8",
    "state/edits.py",
    "        if is_scalar_multiple(stnp.bits_to_f32(base_bits), stnp.bits_to_f32(bits)):",
    "        if False:",
    "whole-tensor constant multiples accepted",
)
m(
    "E9",
    "state/edits.py",
    "def is_scalar_multiple(base: np.ndarray, edit: np.ndarray, rtol: float = 0.012) -> bool:",
    "def is_scalar_multiple(base: np.ndarray, edit: np.ndarray, rtol: float = 0.0) -> bool:",
    "constant-multiple check too tight (misses multiples under bf16 rounding)",
)
m(
    "E10",
    "state/edits.py",
    "if abs(scale - 1.0) < 1e-3:\n        return False",
    "if False:\n        return False",
    "a tiny edit (c close to 1) is mistaken for a rescale",
)
m(
    "E11",
    "state/edits.py",
    "return bool(np.all(np.abs(edited - scale * original) <= rtol * np.abs(scale * original) + 1e-12))",
    "return bool(np.any(np.abs(edited - scale * original) <= rtol * np.abs(scale * original) + 1e-12))",
    "'all entries' becomes 'any entry' (row edits mistaken for rescales)",
)
m(
    "E12",
    "state/edits.py",
    "        if np.array_equal(bits, base_bits):",
    "        if False:",
    "an identical-to-original save is stored as an edit",
)
m(
    "E13",
    "state/edits.py",
    "        self.edits[name], self._bits[name] = stnp.bits_to_f32(bits), bits",
    "        self.edits[name], self._bits[name] = t, bits",
    "edits stored without bf16 rounding",
)
m(
    "E14",
    "state/edits.py",
    'self._export(name)\n        record = self._log("save"',
    'record = self._log("save"',
    "edits not exported to the kernel-visible directory",
)
m(
    "E15",
    "state/edits.py",
    'f"{name}:{stnp.sha256_bits(bits)}\\n"',
    'f"{name}\\n"',
    "state hash ignores tensor contents (identical-request detection breaks)",
)
m(
    "E16",
    "state/edits.py",
    "        self.seq += 1\n",
    "        self.seq += 0\n",
    "hash-chain sequence numbers stop advancing",
)
m(
    "E17",
    "state/edits.py",
    '        if name not in self.edits:\n            raise EditRefused(f"drop_edit',
    '        if False:\n            raise EditRefused(f"drop_edit',
    "dropping a non-existent edit not refused",
)
m(
    "E18",
    "state/edits.py",
    "        del self.edits[name], self._bits[name]\n        self._export(name)",
    "        del self.edits[name], self._bits[name]",
    "dropped edits stay visible to the kernel",
)
m(
    "E19",
    "state/edits.py",
    '"edited_sha256": stnp.sha256_bits(bits), "changed_entries": int((bits != base_bits).sum()),',
    '"edited_sha256": stnp.sha256_bits(bits), "changed_entries": 0,',
    "changed-entry count is wrong",
)
# ---- ledger
m("L1", "state/ledger.py", "        if self.remaining <= 0:", "        if False:", "budget not enforced")
m(
    "L2",
    "state/ledger.py",
    'if any(committed["hash"] == digest for committed in self.s["committed"]):',
    "if False:",
    "identical requests not refused",
)
m(
    "L3",
    "state/ledger.py",
    '        self.s["used"] += 1\n        self.s["committed"]',
    '        self.s["used"] += 0\n        self.s["committed"]',
    "a pass is never charged",
)
m(
    "L4",
    "state/ledger.py",
    '        self.s["pending"] = None\n        self.s["failed"] += 1',
    '        self.s["pending"] = None\n        self.s["used"] += 1\n        self.s["failed"] += 1',
    "a failed request is charged",
)
m(
    "L5",
    "state/ledger.py",
    'self.s["pending"] = {"hash": digest, "type": request.get("type"), "t": time.time()}',
    'self.s["pending"] = {"hash": digest, "type": request.get("type"), "t": time.time()}\n        self.s["used"] += 1',
    "a pass is charged on reserve, before it returns",
)
m(
    "L6",
    "state/ledger.py",
    '(json.dumps(request, sort_keys=True) + "|" + edit_state_hash)',
    "(json.dumps(request, sort_keys=True))",
    "request hash ignores the edit state",
)
m(
    "L7",
    "state/ledger.py",
    "json.dumps(request, sort_keys=True)",
    "json.dumps(request, sort_keys=False)",
    "request hash depends on key order",
)
m(
    "L8",
    "state/ledger.py",
    '            if self.s["budget"] != budget:',
    "            if False:",
    "a reloaded ledger accepts a different budget",
)
m("L9", "state/ledger.py", "        os.replace(tmp, self.path)", "        pass", "the ledger is never persisted")
m(
    "L10",
    "state/ledger.py",
    '            self.s["refused_identical"] += 1',
    '            self.s["refused_identical"] += 0',
    "identical refusals not counted",
)
# ---- request validation
m(
    "V1",
    "service/requests.py",
    "unknown = [problem_id for problem_id in probs if problem_id not in dev_ids]",
    "unknown = []",
    "held-out / unknown problem ids accepted",
)
m(
    "V2",
    "service/requests.py",
    "    if extra:",
    "    if False:",
    "unknown request fields accepted (a free prompt would pass)",
)
m(
    "V3",
    "service/requests.py",
    'GEN_KEYS = {"type", "model", "problems", "n", "max_tokens", "activations"}',
    'GEN_KEYS = {"type", "model", "problems", "n", "max_tokens", "activations", "prompt"}',
    "generation accepts a free prompt (D12 level 2 broken)",
)
m(
    "V4",
    "service/requests.py",
    'cap = caps["answers_both_per_model"] if request["model"] == "both" else caps["answers"]',
    'cap = caps["answers"]',
    "the per-model cap for 'both' is missing",
)
m("V5", "service/requests.py", "if per_model > answer_cap:", "if False:", "the answer cap is missing")
m(
    "V6",
    "service/requests.py",
    'if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens <= caps["max_tokens"]:',
    "if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not 1 <= max_tokens:",
    "the max_tokens cap is missing",
)
m(
    "V7",
    "service/requests.py",
    "if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1:",
    "if False:",
    "n is not validated",
)
m(
    "V8",
    "service/requests.py",
    '    if request.get("model") not in ("original", "edited"):',
    "    if False:",
    "teacher-forced model not validated",
)
m(
    "V9",
    "service/requests.py",
    "not texts or not all(isinstance(text, str) and text for text in texts)",
    "not all(isinstance(text, str) and text for text in texts)",
    "empty text list accepted",
)
m("V10", "service/requests.py", '    if len(texts) > caps["texts"]:', "    if False:", "the text-count cap is missing")
m(
    "V11",
    "service/requests.py",
    'if any(len(text) > caps["max_chars_per_text"] for text in texts):',
    "if False:",
    "the text-length cap is missing",
)
m(
    "V12",
    "service/requests.py",
    "if not isinstance(returns, dict) or set(returns) - RETURN_KEYS:",
    "if not isinstance(returns, dict):",
    "unknown return keys accepted",
)
m(
    "V13",
    "service/requests.py",
    'isinstance(returns["topk"], int) and 1 <= returns["topk"] <= caps["topk"]',
    'isinstance(returns["topk"], int) and 1 <= returns["topk"]',
    "the topk cap is missing",
)
m(
    "V14",
    "service/requests.py",
    '        if len(texts) > caps["attn_max_texts"]:',
    "        if False:",
    "attention accepted for many texts",
)
m(
    "V15",
    "service/requests.py",
    'if set(_ints(returns["attn_layers"], 0, caps["n_layers"], \'"attn_layers"\')) - set(\n            caps["full_attention_layers"]\n        ):',
    "if False:",
    "attention accepted for non-full-attention layers",
)
m(
    "V16",
    "service/requests.py",
    '("hidden_states", caps["n_layers"])',
    '("hidden_states", caps["n_layers"] + 9)',
    "hidden-state layer range too wide",
)
m(
    "V17",
    "service/requests.py",
    "lowest <= i <= highest for i in values",
    "lowest <= i for i in values",
    "list-of-int range check ignores the upper bound",
)
m(
    "V18",
    "service/requests.py",
    'if request_type == "generate":\n        if request.get("model") not in ("original", "edited", "both"):',
    'if request_type == "generate":\n        if False:',
    "generation model not validated",
)
m(
    "V19",
    "service/requests.py",
    'LOGPROB_KEYS = {\n        "mean_token_logprob",',
    "LOGPROB_KEYS = {",
    "the exact-only arm leaks log-probs",
)
m(
    "V20",
    "service/requests.py",
    'EXACT_KEYS = {\n    "accuracy",',
    "EXACT_KEYS = {",
    "the log-prob-only arm leaks accuracy",
)
m(
    "V21",
    "service/requests.py",
    'filtered = self._drop(summary, self.LOGPROB_KEYS if self.form == "exact" else self.EXACT_KEYS)',
    'filtered = self._drop(summary, self.EXACT_KEYS if self.form == "exact" else self.LOGPROB_KEYS)',
    "feedback arms swapped",
)
# ---- tool server
m(
    "T1",
    "tools/dispatch.py",
    "if not context.explained(explanation):",
    "if False:",
    "no explanation required",
)
m(
    "T2",
    "context.py",
    "return isinstance(explanation, str) and len(explanation.split()) >= self.min_words",
    "return isinstance(explanation, str) and len(explanation.split()) >= 0",
    "an empty explanation counts as one",
)
m(
    "T3",
    "tools/dispatch.py",
    "if not context.lock.acquire(blocking=False):",
    "if False:",
    "calls are not serialized",
)
m(
    "T4",
    "tools/utils/charging.py",
    'context.ledger.commit(request_hash, {"edit_hash": context.store.state_hash()})',
    "pass",
    "a returned pass is never charged",
)
m(
    "T5",
    "tools/utils/charging.py",
    "context.ledger.fail(request_hash)",
    "context.ledger.commit(request_hash)",
    "a failed request is charged",
)
m(
    "T6",
    "tools/forward_pass.py",
    "**self.policy.filter(call.summary),",
    "**call.summary,",
    "the feedback policy is bypassed",
)
m(
    "T6b",
    "tools/forward_pass.py",
    "shown=self.policy.filter,",
    "shown=None,",
    "the audit record shows more than the agent was shown",
)
m(
    "T7",
    "tools/forward_pass.py",
    'validated = validate_request(\n                resolve_texts_file(context, request),\n                context.dev_ids,\n                {**context.caps, "allow_hooks": self.hooks_enabled},\n            )',
    "validated = request",
    "requests are not validated",
)
m(
    "T8",
    "tools/python.py",
    'context.state["python_blocked"] += 1',
    "pass",
    "blocked attempts are not recorded",
)
m(
    "T9",
    "tools/python.py",
    "if context.store.state_hash() != before:",
    "if False:",
    "edit changes are not logged",
)
m("T10", "tools/dispatch.py", 'context.state["unexplained_streak"] = 0', "", "the unexplained streak is never reset")
m(
    "T11",
    "context.py",
    'self.state["refused"][reason] = self.state["refused"].get(reason, 0) + 1',
    'self.state["refused"][reason] = 0',
    "refusals are not counted",
)
m(
    "T12",
    "setup/__init__.py",
    "if launcher is launch_plain and not allow_unsafe_launcher:",
    "if False:",
    "the unconfined launcher is allowed silently",
)
m(
    "T13",
    "tools/utils/charging.py",
    'json.dump(summary, open(os.path.join(context.dir, "requests", f"{prefix}_{call_index}.done.json"), "w"), indent=1)',
    "pass",
    "full results are not saved for us",
)
m(
    "T14",
    "tools/dispatch.py",
    'with open(os.path.join(context.dir, "explanations.md"), "a") as file:',
    'with open(os.path.join(context.dir, "explanations.md.unused"), "a") as file:',
    "explanations are not recorded",
)
m("T15", "tools/base.py", "OUT_CAP = 10_000", "OUT_CAP = 10_000_000", "forward-pass output is not cut")
m(
    "T16",
    "tools/utils/charging.py",
    'open(os.path.join(context.dir, "requests", f"{prefix}_{call_index}.json"), "w"),',
    'open(os.devnull, "w"),',
    "requests are not recorded",
)
m(
    "T18",
    "kernel/edit_bridge.py",
    'not isinstance(name, str) or "/" in name or name.startswith(".")',
    "False",
    "a tensor name can climb out of the proposal folder",
)
m(
    "T19",
    "kernel/edit_bridge.py",
    'os.path.join(self.proposals_dir, name + ".npy")',
    'rpc_message["path"]',
    "the parent trusts a path sent by the sandboxed process",
)
m(
    "T20",
    "setup/staging.py",
    'source = os.path.realpath(os.path.join(model_dir, "model.safetensors"))',
    'source = os.path.join(model_dir, "model.safetensors")',
    "the sandbox is given a dangling cache symlink",
)
m(
    "T17",
    "context.py",
    'manifest = self.store.export_final(os.path.join(self.dir, "final"))',
    "manifest = {'state_hash': '', 'tensors': []}",
    "the final edit is not exported",
)
# ---- kernel (parent)
m("K1", "kernel/scan.py", "for pattern, reason in FORBIDDEN:", "for pattern, reason in []:", "no static scan")
m("K2", "kernel/process.py", "        if self.runs >= self.max_runs:", "        if False:", "the run cap is missing")
m(
    "K3",
    "kernel/process.py",
    "deadline = start_time + self.timeout",
    "deadline = start_time + self.timeout * 1000",
    "no wall-clock limit",
)
m(
    "K4",
    "kernel/process.py",
    "            if self.proc.poll() is None and _rss_mb(self.proc.pid) > self.mem_mb:",
    "            if False:",
    "no memory limit",
)
m("K5", "kernel/process.py", "        if len(text) > self.out_cap:", "        if False:", "output is not cut")
m(
    "K6",
    "kernel/process.py",
    "for descendant_pid in _descendants(self.proc.pid):",
    "for descendant_pid in []:",
    "a timed-out kernel is not killed",
)
m(
    "K7",
    "kernel/process.py",
    "except Exception as error:  # EditRefused and anything else: the message goes back to the kernel",
    "except KeyError as error:",
    "edit refusals crash the run instead of reaching the agent",
)
m(
    "K8",
    "kernel/process.py",
    'return RunResult("error" if message["error"] else "ok", text, elapsed)',
    'return RunResult("ok", text, elapsed)',
    "errors are reported as success",
)
m("K9", "kernel/sandbox.py", '"--new-session", "--unshare-all",', '"--new-session",', "the sandbox keeps the network")
m(
    "K10",
    "kernel/sandbox.py",
    '"env",\n        "-i",\n        "bwrap",',
    '"bwrap",',
    "the sandbox keeps the environment (credentials)",
)
m(
    "K50",
    "kernel/sandbox.py",
    "    if alias and alias not in bases:",
    "    if False:",
    "the venv's python cannot start inside the sandbox",
)
m(
    "K11",
    "kernel/sandbox.py",
    '"bwrap", "--die-with-parent", "--new-session",',
    '"bwrap", "--new-session",',
    "the sandbox can outlive the harness",
)
m(
    "K12",
    "kernel/sandbox.py",
    '"--ro-bind", spec.model_dir, "/model"',
    '"--bind", spec.model_dir, "/model"',
    "the weights are writable inside the sandbox",
)
m(
    "K13",
    "kernel/sandbox.py",
    '"--ro-bind", spec.edits_dir, "/edits"',
    '"--bind", spec.edits_dir, "/edits"',
    "the edit state is writable inside the sandbox",
)
m(
    "K14",
    "kernel/sandbox.py",
    '"--ro-bind", spec.data_dir, "/data"',
    '"--bind", spec.data_dir, "/data"',
    "the data is writable inside the sandbox",
)
m(
    "K15",
    "kernel/sandbox.py",
    '"--ro-bind", spec.runtime_dir, "/opt/runtime"',
    '"--bind", spec.runtime_dir, "/opt/runtime"',
    "the runtime code is writable inside the sandbox",
)
m(
    "K16",
    "kernel/sandbox.py",
    '"--proc",\n        "/proc",\n        "--dev",\n        "/dev",',
    '"--proc",\n        "/proc",\n        "--dev-bind",\n        "/dev",\n        "/dev",',
    "the sandbox sees the host devices (GPU)",
)
m(
    "K17",
    "kernel/sandbox.py",
    '"--bind", spec.work_dir, "/work"',
    '"--bind", os.path.dirname(spec.work_dir), "/work"',
    "the sandbox's /work is the parent directory (exposes the run folder)",
)
m(
    "K18",
    "kernel/process.py",
    "        self.runs += 1\n        self._oom = False",
    "        self._oom = False",
    "code runs are never counted",
)
# ---- kernel worker (runs inside the sandbox)
m(
    "W1",
    "kernel/runtime/kernel_worker.py",
    '    sys.modules["transformers"] = None',
    "    pass",
    "the model classes can be imported in the kernel",
)
m(
    "W2",
    "kernel/runtime/kernel_worker.py",
    "        torch.Tensor.backward = blocked",
    "        pass",
    "Tensor.backward is allowed",
)
m(
    "W3",
    "kernel/runtime/kernel_worker.py",
    "        torch.autograd.grad = blocked",
    "        pass",
    "torch.autograd.grad is allowed",
)
m(
    "W4",
    "kernel/runtime/kernel_worker.py",
    "        torch.autograd.backward = blocked",
    "        pass",
    "torch.autograd.backward is allowed",
)
m(
    "W5",
    "kernel/runtime/kernel_worker.py",
    "return _wrap(np.load(file_path)) if os.path.exists(file_path) else load_original(name)",
    "return load_original(name)",
    "load() ignores the agent's edits",
)
m("W6", "kernel/runtime/kernel_worker.py", "os.dup2(_null, 1)", "pass", "C-level output can corrupt the protocol")
m(
    "W7",
    "kernel/runtime/kernel_worker.py",
    'if not reply.get("ok"):\n        raise EditRefused(reply.get("error", "refused"))',
    'if False:\n        raise EditRefused(reply.get("error", "refused"))',
    "refused edits look like successes to the agent",
)
m(
    "W8",
    "kernel/runtime/kernel_worker.py",
    "if os.path.exists(file_path):\n            os.remove(file_path)",
    "pass",
    "proposed-edit files accumulate in /work",
)

# ======================= batch 2: the modules added after the first mutation run =======================
# ---- run auditor
m(
    "R1",
    "audit/run_audit.py",
    'if not (ledger["used"] == len(ok_fwd) == len(done) == len(ledger["committed"])):',
    "if False:",
    "ledger / forward records / result files may disagree",
)
m(
    "R2",
    "audit/run_audit.py",
    'if [call["k"] for call in ledger["committed"]] != list(range(1, ledger["used"] + 1)):',
    "if False:",
    "committed pass numbers not checked",
)
m(
    "R3",
    "audit/run_audit.py",
    'if ledger["budget"] is not None and ledger["used"] > ledger["budget"]:',
    "if False:",
    "overspending the budget not noticed",
)
m("R4", "audit/run_audit.py", 'if ledger.get("pending"):', "if False:", "a pending (interrupted) pass not noticed")
m(
    "R5",
    "audit/run_audit.py",
    'if [call["seq"] for call in chain] != list(range(1, len(chain) + 1)):',
    "if False:",
    "gaps in the edit chain not noticed",
)
m(
    "R6",
    "audit/run_audit.py",
    '    if chain and state.get("edit_hash") and chain[-1]["state_hash"] != state["edit_hash"]:',
    "    if False:",
    "state.json vs chain mismatch not noticed",
)
m(
    "R7",
    "audit/run_audit.py",
    'if recomputed != manifest["state_hash"]:',
    "if False:",
    "exported tensors not checked against the manifest",
)
m(
    "R8",
    "audit/run_audit.py",
    'if chain and chain[-1]["state_hash"] != manifest["state_hash"]:',
    "if False:",
    "final edit vs chain mismatch not noticed",
)
m(
    "R9",
    "audit/run_audit.py",
    "if SECRET.search(text) or any(secret and secret in text for secret in secrets):",
    "if False:",
    "secrets not scanned",
)
m(
    "R10",
    "audit/run_audit.py",
    r'SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}|CLAUDE_CODE_OAUTH_TOKEN\s*[=:]\s*\S{8,}")',
    r'SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}")',
    "the env-assignment token pattern is missing",
)
m(
    "R11",
    "audit/run_audit.py",
    r'SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}|CLAUDE_CODE_OAUTH_TOKEN\s*[=:]\s*\S{8,}")',
    r'SECRET = re.compile(r"CLAUDE_CODE_OAUTH_TOKEN\s*[=:]\s*\S{8,}")',
    "the sk-ant token pattern is missing",
)
m("R12", "audit/run_audit.py", "        if not inits:", "        if False:", "a missing init record is not noticed")
m(
    "R13",
    "audit/run_audit.py",
    'if sorted(init_record.get("tools", [])) != sorted(allowed_tools):',
    "if False:",
    "a wrong session tool list is not noticed",
)
m(
    "R14",
    "audit/run_audit.py",
    '        if bad:\n            issues.append(f"the model attempted tools',
    '        if False:\n            issues.append(f"the model attempted tools',
    "an unauthorized tool attempt is not noticed",
)
m("R15", "audit/run_audit.py", "    if unknown:", "    if False:", "unknown record kinds not noticed")
m(
    "R16",
    "audit/run_audit.py",
    'issues.append(f"unparseable line {line_number} in {os.path.basename(path)}")',
    "pass",
    "a corrupt log line is silently skipped",
)
m(
    "R17",
    "audit/run_audit.py",
    '    return {"ok": not issues, "issues": issues, "info": info}',
    '    return {"ok": True, "issues": issues, "info": info}',
    "the verdict ignores the issues",
)
m(
    "R18",
    "audit/run_audit.py",
    "} | CHARGED_KINDS",
    '} | CHARGED_KINDS | {"shell"}',
    "an unknown record kind is allowed",
)
# ---- data package
m("D1", "setup/datapkg.py", "    if extra:", "    if False:", "stray files in the data package accepted")
m("D2", "setup/datapkg.py", "if package_ids & hidden:", "if False:", "problems shared with a hidden split accepted")
m(
    "D3",
    "setup/datapkg.py",
    'for split in ("heldout", "transfer_t1", "transfer_t2"):',
    'for split in ("heldout", "transfer_t1"):',
    "transfer_t2 not checked for leaks",
)
m(
    "D4",
    "setup/datapkg.py",
    'for split in ("heldout", "transfer_t1", "transfer_t2"):',
    'for split in ("transfer_t1", "transfer_t2"):',
    "held-out not checked for leaks",
)
m(
    "D5",
    "setup/datapkg.py",
    'FIELDS = ("id", "question", "answer", "op", "format", "digits_a", "digits_b", "carries")',
    'FIELDS = ("id", "question", "answer", "op", "format", "digits_a", "digits_b", "carries", "cell")',
    "an extra (generator) field leaks into dev.jsonl",
)
m(
    "D6",
    "setup/datapkg.py",
    'items = stratified(synth_data.load(version, "dev"), n_problems, seed)',
    'items = stratified(synth_data.load(version, "heldout"), n_problems, seed)',
    "the package is built from the HELD-OUT split",
)
# ---- SDK adapter
m(
    "S1",
    "drivers/claude_agent_sdk.py",
    "tools=[],\n        allowed_tools=allowed_names(context),",
    "allowed_tools=allowed_names(context),",
    "built-in tools are not disabled",
)
m(
    "S2",
    "drivers/claude_agent_sdk.py",
    'permission_mode="dontAsk"',
    'permission_mode="bypassPermissions"',
    "permissions are bypassed",
)
m(
    "S3",
    "drivers/claude_agent_sdk.py",
    "strict_mcp_config=True,",
    "strict_mcp_config=False,",
    "other MCP servers are loaded",
)
m(
    "S4",
    "drivers/claude_agent_sdk.py",
    "setting_sources=[],\n        skills=[]",
    "skills=[]",
    "settings are loaded from disk",
)
m(
    "S5",
    "drivers/claude_agent_sdk.py",
    "setting_sources=[],\n        skills=[]",
    "setting_sources=[]",
    "skills are available",
)
m(
    "S6",
    "drivers/claude_agent_sdk.py",
    'extra_args={"disable-slash-commands": None}',
    "extra_args={}",
    "slash commands are available",
)
m(
    "S7",
    "drivers/claude_agent_sdk.py",
    'return [f"mcp__{SERVER}__{name}" for name in context.registry.names()]',
    'return [f"mcp__{SERVER}__{name}" for name in context.registry.names()] + [f"mcp__{SERVER}__shell"]',
    "a third tool is allowed",
)
m(
    "S8",
    "drivers/claude_agent_sdk.py",
    "allowed = name in allowed_names(context)",
    "allowed = True",
    "the hook allows every tool",
)
m(
    "S9",
    "drivers/claude_agent_sdk.py",
    '"permissionDecision": "deny"',
    '"permissionDecision": "allow"',
    "the hook's deny is an allow",
)
m("S10", "drivers/claude_agent_sdk.py", "if k not in keep:", "if False:", "the environment is not scrubbed")
m("S11", "drivers/claude_agent_sdk.py", "if mode & 0o077:", "if False:", "a world-readable token file is accepted")
m(
    "S12",
    "drivers/claude_agent_sdk.py",
    'os.environ["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"\n    return',
    "return",
    "auto-memory is not disabled",
)
m("S13", "drivers/claude_agent_sdk.py", 'reply["is_error"] = True', "pass", "internal errors are reported as successes")
m(
    "S14",
    "tools/dispatch.py",
    'context.record_audit("harness_error", tool=name, error=repr(exception))',
    "pass",
    "internal errors are not logged",
)
m(
    "S15",
    "drivers/claude_agent_sdk.py",
    '[name["name"] for name in event_record.get("blocks", []) if name.get("type") == "tool_use"]\n        if event_record and event_record["type"] == "assistant"\n        else []',
    "[]",
    "tool uses are not extracted",
)
m(
    "S16",
    "loop.py",
    "elif context.closed_reason:  # the query ran out of turns while refused calls kept coming",
    "elif False:  # the query ran out of turns while refused calls kept coming",
    "the closing prompt is never sent in a closed session",
)
m(
    "S17",
    "loop.py",
    "elif not outcome.capped:  # the model replied without a tool call: its final choice and report",
    "elif False:  # the model replied without a tool call: its final choice and report",
    "a plain reply does not end the run",
)
m(
    "S18",
    "loop.py",
    "del notices[turn]",
    "pass",
    "a notice is delivered repeatedly",
)
m(
    "S19",
    "loop.py",
    'ended = context.closed_reason or "early_finish"',
    'ended = "early_finish"',
    "the reason a run ended ignores a closed session",
)
m(
    "S20",
    "drivers/claude_agent_sdk.py",
    'context.record_audit("audit_hook", tool=name, allowed=allowed)',
    "pass",
    "the hook does not log",
)
m(
    "S51",
    "drivers/claude_agent_sdk.py",
    'os.environ["ANTHROPIC_API_KEY"] = _read_secret(api_key_file)',
    "pass",
    "the API key file is ignored",
)
m(
    "A50",
    "audit/run_audit.py",
    'for block in event.get("blocks") or []:',
    "for block in []:",
    "a tool call nested in an assistant record is not seen",
)
m(
    "S21",
    "drivers/claude_agent_sdk.py",
    'os.environ.pop("ANTHROPIC_API_KEY", None)  # an inherited key must never override the chosen credential',
    "",
    "an API key is not removed explicitly (redundant with the allowlist)",
)
# ---- real forward-pass service and evaluator (GPU)
m(
    "H1",
    "service/hf.py",
    'return [self.tok(text, add_special_tokens=True)["input_ids"] for text in texts]',
    'return [self.tok(text, add_special_tokens=False)["input_ids"] for text in texts]',
    "teacher-forced texts lose the <bos> convention",
)
m(
    "H2",
    "service/hf.py",
    "add_special_tokens=True,\n            log=lambda *_: None,",
    "add_special_tokens=False,\n            log=lambda *_: None,",
    "generation prompts lose the <bos> convention",
)
m(
    "H3",
    "service/hf.py",
    'if request["n"] != 1:',
    "if False:",
    "sampling counts other than 1 accepted under greedy decoding",
)
m(
    "H4",
    "service/hf.py",
    'if request.get("activations"):',
    "if False:",
    "activations on generation accepted",
)
m(
    "H5",
    "service/hf.py",
    "if name not in want:\n                    params[name].copy_(base[name])\n                    del self._applied[name]",
    "if name not in want:\n                    del self._applied[name]",
    "dropped edits are not reverted",
)
m(
    "H6",
    "service/hf.py",
    "if self._applied.get(name) != tag:",
    "if name not in self._applied:",
    "a replacement edit of the same tensor is skipped",
)
m(
    "H7",
    "service/hf.py",
    'model = self._model(request["model"])\n        if request["model"] == "edited":\n            self.sync(store)',
    'model = self._model(request["model"])',
    "teacher-forced 'edited' runs the stale edit copy",
)
m(
    "H8",
    "service/hf.py",
    'if request["model"] in ("edited", "both"):\n            self.sync(store)\n        summaries = {}',
    "if False:\n            self.sync(store)\n        summaries = {}",
    "generation 'edited' runs the stale edit copy",
)
m("H9", "service/hf.py", "        if total > MAX_TOTAL_TOKENS:", "        if False:", "the token total is not capped")
m(
    "H10",
    "service/hf.py",
    "if estimated_bytes > MAX_RETURN_BYTES:",
    "if False:",
    "the returned bytes are not capped",
)
m("H11", "service/hf.py", 'if returns.get("attn_layers"):', "if False:", "attention requests are accepted")
m(
    "H12",
    "service/hf.py",
    "differences = edited_correct - original_correct",
    "differences = original_correct - edited_correct",
    "the paired difference has the wrong sign",
)
m(
    "H13",
    "service/hf.py",
    '"samples_wrong_to_right": int((differences > 0).sum()),\n                "samples_right_to_wrong": int((differences < 0).sum())',
    '"samples_wrong_to_right": int((differences < 0).sum()), "samples_right_to_wrong": int((differences > 0).sum())',
    "wrong-to-right and right-to-wrong are swapped",
)
m(
    "H14",
    "service/hf.py",
    "replace(wsp_generate.GEMMA3, temperature=0.0, max_tokens=max_tokens)",
    "replace(wsp_generate.GEMMA3, temperature=1.0, max_tokens=max_tokens)",
    "generation samples instead of decoding greedily",
)
m(
    "H15",
    "service/hf.py",
    "log_probs = torch.log_softmax(output.logits[row, : length - 1].float(), -1)",
    "log_probs = torch.log_softmax(output.logits[row, 1:length].float(), -1)",
    "log-probs are shifted by one position",
)
m(
    "V1b",
    "evaluation/evaluator.py",
    "    if bad:\n        raise RuntimeError",
    "    if False:\n        raise RuntimeError",
    "a mis-applied edit is evaluated anyway",
)
m(
    "V2b",
    "evaluation/evaluator.py",
    'if applied_hash != tensor["edited_sha256"]:',
    "if False:",
    "applied weights are not verified",
)
m(
    "V3b",
    "evaluation/evaluator.py",
    "differences = np.asarray(edited_scores, float) - np.asarray(original_scores, float)",
    "differences = np.asarray(original_scores, float) - np.asarray(edited_scores, float)",
    "the evaluator's paired difference has the wrong sign",
)
m(
    "V4b",
    "evaluation/evaluator.py",
    '    best = max(seen, key=lambda r: r["diff"]) if seen else None',
    '    best = min(seen, key=lambda r: r["diff"]) if seen else None',
    "the agent's best measurement is the worst",
)


def _split_top(pattern):
    """Split a regex at its top-level '|' (not inside parentheses). Escaped characters (\\( \\) \\|) are literals and are skipped."""
    parts, depth, cur, i = [], 0, "", 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\" and i + 1 < len(pattern):
            cur += pattern[i : i + 2]
            i += 2
            continue
        if ch == "[":  # a character class: its parentheses and bars are literals
            j = i + 1
            while j < len(pattern) and pattern[j] != "]":
                j += 2 if pattern[j] == "\\" else 1
            cur += pattern[i : j + 1]
            i = j + 1
            continue
        depth += (ch == "(") - (ch == ")")
        if ch == "|" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
        i += 1
    return parts + [cur]


def _pattern_variants(pattern):
    """Every way to delete ONE alternative: a top-level alternative, or one alternative inside a single-level group `(a|b|c)`. Only viable (compilable, different) regexes."""
    import re

    out = []
    top = _split_top(pattern)
    for j in range(len(top)):
        if len(top) > 1:
            out.append(("|".join(top[:j] + top[j + 1 :]), f"top alternative {top[j]!r}"))
        for m in re.finditer(r"(?<!\\)\(([^()]*\|[^()]*)(?<!\\)\)", top[j]):
            inner = m.group(1).split("|")
            for k, alt in enumerate(inner):
                new_group = "(" + "|".join(inner[:k] + inner[k + 1 :]) + ")" if len(inner) > 2 else inner[1 - k]
                new_top = top[j][: m.start()] + new_group + top[j][m.end() :]
                out.append(("|".join(top[:j] + [new_top] + top[j + 1 :]), f"{alt!r} inside group {m.group(0)}"))
    ok = []
    for new, why in out:
        try:
            re.compile(new)
        except re.error:
            continue
        if new != pattern:
            ok.append((new, why))
    return ok


# ---- tools, dispatch, registry, run context (new code)
m("N1", "tools/dispatch.py", "if not context.explained(explanation):", "if False:", "the explanation rule is skipped")
m("N2", "tools/dispatch.py", "if not context.lock.acquire(blocking=False):", "if False:", "calls are not serialised")
m("N3", "tools/dispatch.py", "context.lock.release()", "pass", "the lock is never released")
m(
    "N4",
    "tools/dispatch.py",
    "text = cut_output(tool.run(context, **given))",
    "text = tool.run(context, **given)",
    "output is not cut",
)
m(
    "N5",
    "tools/dispatch.py",
    "given = {key: arguments[key] for key in tool.properties if key in arguments}",
    "given = dict(arguments)",
    "undeclared arguments reach the tool",
)
m("N6", "tools/dispatch.py", "if tool is None:", "if False:", "an unknown tool is not refused")
m(
    "N7",
    "tools/dispatch.py",
    "return ToolResult(INTERNAL_ERROR, is_error=True)",
    "return ToolResult(INTERNAL_ERROR)",
    "a crash is reported as a success",
)
m(
    "N8",
    "tools/dispatch.py",
    "file.write(f\"## call {context.state['calls']} ({name})\\n{explanation.strip()}\\n\\n\")",
    "pass",
    "explanations are not recorded",
)
m("N9", "tools/dispatch.py", 'context.state["unexplained_streak"] = 0', "pass", "the unexplained streak is not reset")
m("N10", "tools/base.py", 'required.append("explanation")', "pass", "the explanation is not required by the schema")
m(
    "N11",
    "tools/base.py",
    'properties["explanation"] = {"type": "string", "description": EXPLANATION_DESCRIPTION}',
    "pass",
    "the schema has no explanation property",
)
m("N12", "tools/registry.py", "if tool.name in self._tools:", "if False:", "duplicate tool names are accepted")
m(
    "N13",
    "tools/registry.py",
    "if not NAME_PATTERN.fullmatch(tool.name):",
    "if False:",
    "invalid tool names are accepted",
)
m("N14", "tools/registry.py", "if undeclared:", "if False:", "required but undeclared arguments are accepted")
m(
    "N15",
    "context.py",
    "return isinstance(explanation, str) and len(explanation.split()) >= self.min_words",
    "return True",
    "any explanation is accepted",
)
m(
    "N16",
    "context.py",
    'self.state["refused"][reason] = self.state["refused"].get(reason, 0) + 1',
    "pass",
    "refusals are not counted",
)
m("N17", "context.py", '"tools": registry.names(),', '"tools": [],', "the offered tools are not recorded")
m(
    "N18",
    "tools/__init__.py",
    "return [PythonTool(), ForwardPassTool(policy, hooks_profile)]",
    "return [PythonTool(), ForwardPassTool(hooks_profile=hooks_profile)]",
    "the feedback policy is dropped",
)
m(
    "N19",
    "audit/run_audit.py",
    "return tuple(names) if names else DEFAULT_TOOLS",
    "return DEFAULT_TOOLS",
    "the audit ignores the run's recorded tools",
)


# ---- run loop and the Claude SDK driver (new code)
m("L1", "loop.py", "if outcome.failure:", "if False:", "a failed query does not end the run")
m("L2", "loop.py", "elif n_turns >= max_turns:", "elif False:", "the turn cap is ignored")
m(
    "C1",
    "loop.py",
    'context.state["turn_cap_reached"] = True',
    "pass",
    "the turn cap does not close the session",
)
m(
    "C2",
    "context.py",
    'if self.ledger.remaining <= 0:\n            return "budget_spent"',
    'if False:\n            return "budget_spent"',
    "spending the budget does not close the session",
)
m(
    "C3",
    "tools/dispatch.py",
    "if context.closed_reason:",
    "if False:",
    "a closed session still runs tools",
)
m(
    "C4",
    "tools/forward_pass.py",
    'if context.closed_reason:\n            result["session"] = CLOSING_NOTE',
    'if False:\n            result["session"] = CLOSING_NOTE',
    "the last pass does not say the session is closed",
)
m(
    "C5",
    "loop.py",
    'context.record_event({"type": "prompt", "text": text})',
    "pass",
    "the prompts sent to the agent are not in the transcript",
)
m(
    "D50",
    "setup/datapkg.py",
    "if n_items is None or n_items >= len(items):",
    "if False:",
    "a package with no size limit is not the whole dev split",
)
m(
    "C6",
    "drivers/claude_agent_sdk.py",
    'event_record.get("num_turns") or turns,',
    "turns,",
    "turns are counted as messages, not as the SDK's turns",
)
m(
    "C7",
    "context.py",
    'json.dumps({"t": round(time.time(), 3), **record}, default=str)',
    "json.dumps(record, default=str)",
    "events carry no time",
)
m(
    "X1",
    "tools/utils/texts.py",
    "if not real.startswith(root + os.sep) or not os.path.isfile(real):",
    "if not os.path.isfile(real):",
    "a texts path may leave /work (or /data) through a symlink or ..",
)
m(
    "X2",
    "tools/utils/texts.py",
    "if os.path.getsize(real) > MAX_WORK_FILE_BYTES:",
    "if False:",
    "the size cap of a texts file is ignored",
)
m(
    "X3",
    "tools/scope.py",
    "if layer is None or layer not in available:",
    "if False:",
    "an unknown layer is accepted",
)
m(
    "X4",
    "tools/scope.py",
    "if len(texts) > MAX_TEXTS:",
    "if False:",
    "the number of texts is not limited",
)
m(
    "X5",
    "interp/artifacts.py",
    "if sha256_file(path) != expected:",
    "if False:",
    "a changed artifact file is accepted",
)
m(
    "X6",
    "setup/__init__.py",
    "if needing and artifacts is None:",
    "if False:",
    "a tool can start without the artifacts it needs",
)
m(
    "X7",
    "tools/scope.py",
    "0 <= f < width",
    "0 <= f",
    "a feature number past the last feature is accepted",
)
m(
    "X8",
    "tools/scope.py",
    'return CLOSING_NOTE if context.closed_reason else ""',
    'return ""',
    "the last interpretation call does not announce the closing",
)
m(
    "X9",
    "tools/transcoder.py",
    'return ("mlp_in", "mlp_out")',
    'return ("resid", "resid")',
    "a transcoder reads the residual stream",
)
m(
    "X10",
    "interp/artifacts.py",
    "return out + x @ self.skip if self.skip is not None else out",
    "return out",
    "the skip path of a skip-transcoder is dropped",
)
m(
    "X11",
    "tools/utils/charging.py",
    "request_hash = context.ledger.reserve(request, context.store.state_hash())",
    'request_hash = ""',
    "a model call is not reserved against the budget",
)
m(
    "X12",
    "setup/__init__.py",
    '"artifacts",\n            root=artifacts.root,',
    '"artifacts_x",\n            root=artifacts.root,',
    "the artifact hashes are not recorded",
)
m(
    "X13",
    "tools/scope.py",
    "contribution = output - scope.b_dec",
    "contribution = output",
    "decode counts the decoder bias as the features' own part",
)
m(
    "X14",
    "tools/scope.py",
    "or len(feature_values) != len(feature_ids)",
    "or False",
    "decode accepts a different number of values than features",
)
m(
    "X15",
    "tools/scope.py",
    "indptr.append(indptr[-1] + len(feature_ids))",
    "indptr.append(indptr[-1])",
    "the sparse row pointers of encode are wrong",
)
m(
    "X16",
    "tools/scope.py",
    "positions = self._positions(positions, MAX_ENCODE_POSITIONS)",
    "positions = self._positions(positions, 10**9)",
    "encode accepts any number of positions",
)
m(
    "X17",
    "tools/scope.py",
    "math.isfinite(v) and abs(v) <= MAX_FEATURE_VALUE",
    "True",
    "decode accepts non-finite or huge values",
)
m(
    "X18",
    "tools/scope.py",
    "len({*layers}) > MAX_ENCODE_LAYERS",
    "False",
    "encode accepts any number of layers in one call",
)
m(
    "X19",
    "tools/scope.py",
    "if shown >= MAX_ENCODE_ROWS_SHOWN:",
    "if False:",
    "encode prints every row however many",
)
m(
    "X20",
    "state/edits.py",
    "delta = np.float32(scale) * (b_array @ a_array)",
    "delta = b_array @ a_array",
    "the low-rank scale is ignored",
)
m(
    "X21",
    "state/edits.py",
    "if not 1 <= rank <= MAX_LORA_RANK:",
    "if False:",
    "a low-rank change of any rank is accepted",
)
m(
    "X22",
    "state/edits.py",
    "if np.array_equal(stnp.bf16_bits(base + delta), stnp.bf16_bits(base)):",
    "if False:",
    "a change below bfloat16 resolution gets a generic message",
)
m(
    "X23",
    "state/edits.py",
    "if (b_array.shape[0], a_array.shape[1]) != (out_features, in_features):",
    "if False:",
    "low-rank factors of the wrong outer shape are accepted",
)
m(
    "X24",
    "state/edits.py",
    "if name not in self.base.names() or len(self.base.shape(name)) != 2:",
    "if name not in self.base.names():",
    "a low-rank change of a non-matrix is attempted",
)
m(
    "X25",
    "state/edits.py",
    "agreement = float((realized * delta).sum() / max(norm_product, 1e-30))",
    "agreement = 1.0",
    "the agreement of a low-rank change with its bfloat16 rounding is always reported as perfect",
)
m(
    "X26",
    "tools/lora.py",
    "if not real.startswith(work + os.sep) or not os.path.isfile(real):",
    "if not os.path.isfile(real):",
    "a low-rank factor file outside /work is read",
)
m(
    "X27",
    "tools/lora.py",
    "if os.path.getsize(real) > MAX_FACTOR_BYTES:",
    "if False:",
    "a huge low-rank factor file is loaded",
)
m(
    "X28",
    "tools/lora.py",
    "if isinstance(scale, bool) or not isinstance(scale, (int, float)):",
    "if False:",
    "a boolean or non-number scale is accepted",
)
m(
    "X29",
    "audit/run_audit.py",
    '"artifacts",\n    "lora",',
    '"artifacts",',
    "a run with a low-rank change is flagged as having an unknown record kind",
)
m(
    "HK1",
    "service/hooks.py",
    '(required with hooks).\n    """\n    if not isinstance(hooks, list) or not 1 <= len(hooks) <= MAX_HOOKS:',
    '(required with hooks).\n    """\n    if not isinstance(hooks, list):',
    "any number of hooks is accepted",
)
m("HK2", "service/hooks.py", "if action not in ACTIONS:", "if False:", "an unknown hook action is accepted")
m(
    "HK3",
    "service/hooks.py",
    '    if extra:\n        raise BadRequest(f"{where}: {action} does not take',
    '    if False:\n        raise BadRequest(f"{where}: {action} does not take',
    "a hook may carry fields of another action",
)
m("HK4", "service/hooks.py", "if abs(factor) > MAX_FACTOR:", "if False:", "a huge scale factor is accepted")
m(
    "HK5",
    "service/hooks.py",
    'found = text.find(needle) if selector["occurrence"] == "first" else text.rfind(needle)',
    "found = text.find(needle)",
    "the last occurrence is never used",
)
m(
    "HK6",
    "service/hooks.py",
    'return list(range(token, min(token + selector["count"], count)))',
    'return list(range(token, token + selector["count"]))',
    "positions run past the end of the text",
)
m(
    "HK7",
    "service/hooks.py",
    "if match.group(2) not in profile.points:",
    "if False:",
    "an unknown alias is taken as a module path",
)
m(
    "HK8",
    "service/hooks.py",
    "return [p % count for p in selector]",
    "return list(selector)",
    "negative positions are not wrapped",
)
m(
    "HK9",
    "tools/utils/hooks.py",
    "if not real.startswith(work + os.sep) or not os.path.isfile(real):",
    "if not os.path.isfile(real):",
    "a values file outside /work is read",
)
m(
    "HK10",
    "tools/utils/hooks.py",
    "if os.path.getsize(real) > MAX_VALUES_FILE_BYTES:",
    "if False:",
    "a huge values file is read",
)
m(
    "HK11",
    "tools/utils/hooks.py",
    'digest = hashlib.sha256(open(real, "rb").read()).hexdigest()',
    'digest = "0"',
    "two values files with different content look identical",
)
m(
    "HK12",
    "profile.py",
    "if layer is None or isinstance(layer, bool) or not 0 <= layer < self.n_layers:",
    "if layer is None:",
    "a layer outside the model is accepted",
)
m(
    "HK13",
    "profile.py",
    'tuple(i for i, kind in enumerate(layer_types) if kind == "full_attention")',
    "tuple(range(n_layers))",
    "every layer is a full-attention layer",
)
m(
    "HK14",
    "profile.py",
    'name: reason + (" (tied)" if tied and name != "model.norm.weight" else "")',
    "name: reason",
    "a tied output matrix is not reported as tied",
)
m(
    "HK15",
    "state/edits.py",
    "if name in self.protected:",
    "if name in FORBIDDEN:",
    "the store ignores its own protected map",
)
m(
    "HK16",
    "setup/__init__.py",
    'if profile.weight_dtype != "bfloat16":',
    "if False:",
    "a non-bfloat16 checkpoint is accepted",
)
m(
    "HK17",
    "tools/forward_pass.py",
    '{**context.caps, "allow_hooks": self.hooks_enabled}',
    '{**context.caps, "allow_hooks": True}',
    "hooks are allowed when the run did not enable them",
)
m(
    "HK18",
    "service/requests.py",
    'hook_keys = HOOK_REQUEST_KEYS if caps.get("allow_hooks") else set()',
    "hook_keys = HOOK_REQUEST_KEYS",
    "hooks are accepted without the run's option",
)
m("L3", "loop.py", "await driver.close()", "pass", "a conversation is never closed")
m(
    "L4",
    "loop.py",
    "if handoff_after and turns_here >= handoff_after * sessions:",
    "if False:",
    "a handoff never happens",
)
m("L5", "loop.py", "del notices[turn]", "pass", "a notice is delivered again and again")
m(
    "D1",
    "drivers/claude_agent_sdk.py",
    'capped=subtype == "error_max_turns",',
    "capped=False,",
    "the SDK turn cap counts as the agent stopping",
)
m(
    "D2",
    "drivers/claude_agent_sdk.py",
    'failure = None if subtype in ("success", "error_max_turns") else f"result:{subtype}"',
    "failure = None",
    "an SDK failure is not reported",
)
m(
    "D3",
    "drivers/claude_agent_sdk.py",
    'return Outcome(turns, used_tool, failure="result:none")',
    "return Outcome(turns, used_tool)",
    "a stream with no result is not a failure",
)
m(
    "D4",
    "drivers/claude_agent_sdk.py",
    "used_tool |= bool(tool_uses(event_record))",
    "pass",
    "tool use is never noticed",
)
m(
    "D5",
    "drivers/claude_agent_sdk.py",
    "return name[len(MCP_PREFIX) :] if isinstance(name, str) and name.startswith(MCP_PREFIX) else name",
    "return name",
    "events keep the SDK's prefixed tool names",
)


def forbidden_alternatives():
    """One viable mutant per deletable alternative of each static-scan pattern: dropping it must be caught."""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from wsp.harness import kernel

    for i, (pat, _) in enumerate(kernel.FORBIDDEN):
        for j, (new, why) in enumerate(_pattern_variants(pat)):
            yield (f"F{i}.{j}", H + "kernel/scan.py", f'r"{pat}"', f'r"{new}"', f"static scan no longer blocks {why}")


def purge_pyc(rel):
    """Remove cached bytecode of a source file. A mutant that is the SAME SIZE as the original, written in the same second, would otherwise be served from a stale .pyc (the cache is keyed
    on the source's mtime in whole seconds and its size): a restored file could keep running the mutant's code, and one mutant could run another's. (This contaminated earlier runs.)"""
    d, name = os.path.split(os.path.join(ROOT, rel))
    cache = os.path.join(d, "__pycache__")
    if os.path.isdir(cache):
        for fn in os.listdir(cache):
            if fn.startswith(name[:-3] + ".") and fn.endswith(".pyc"):
                os.remove(os.path.join(cache, fn))


def sweep():
    """Kill any kernel worker left behind by a mutant that disabled the kill logic (a spinning orphan would otherwise run forever)."""
    subprocess.run(["pkill", "-9", "-f", "runtime/kernel_worker.py"], capture_output=True)


def run(tests, timeout):
    """-> (outcome, seconds, last_line, failing_test_ids). outcome: 'killed' (pytest rc 1: tests failed), 'survived' (rc 0), 'invalid' (collection/usage error: the mutant did not run),
    'killed-hang' (timeout)."""
    t0 = time.time()
    try:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}  # never cache bytecode of a mutated file
        p = subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "-x", "-q", "-rf", "-p", "no:cacheprovider", *tests],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return "killed-hang", round(time.time() - t0, 1), "TIMEOUT (a hang counts as detected)", []
    failing = [l.split(" ", 1)[1].split(" - ")[0].strip() for l in p.stdout.splitlines() if l.startswith("FAILED ")]
    outcome = "survived" if p.returncode == 0 else "killed" if p.returncode == 1 else "invalid"
    return outcome, round(time.time() - t0, 1), (p.stdout.strip().splitlines() or [""])[-1][:150], failing


# ---- sparse edit specs, save_spec and screen
m("SP1", "state/specs.py", "or not 0 <= value < size:", "or not value < size:", "a negative spec index wraps around")
m(
    "SP2",
    "state/specs.py",
    "if isinstance(value, bool) or not isinstance(value, int)",
    "if not isinstance(value, int)",
    "booleans pass as spec indices",
)
m(
    "SP3",
    "state/specs.py",
    "if len(np.unique(indices)) != len(indices):",
    "if False:",
    "a spec index listed twice is accepted",
)
m(
    "SP4",
    "state/specs.py",
    "if len(np.unique(flat)) != len(flat):",
    "if False:",
    "two pieces of one spec may set the same entry",
)
m(
    "SP5",
    "state/specs.py",
    "        return math.isfinite(float(value))",
    "        return True",
    "a non-finite factor is accepted",
)
m(
    "SP6",
    "state/specs.py",
    "flat[piece_positions] = original[piece_positions] * np.float32(factor)",
    "flat[piece_positions] = flat[piece_positions] * np.float32(factor)",
    "specs compound on the current edit instead of setting original x factor",
)
m("SP7", "state/specs.py", "if total > MAX_SPEC_ENTRIES:", "if False:", "the spec size cap is ignored")
m("SP8", "state/specs.py", "elif len(shape) != 2:", "elif False:", "rows or columns of a non-matrix are attempted")
m(
    "SP9",
    "state/edits.py",
    "checked = {name: self.check(name, tensor) for name, tensor in sorted(tensors.items())}\n        return [self._store(name, bits, stnp.bf16_bits(self.base.f32(name))) for name, bits in checked.items()]",
    "return [self._store(name, self.check(name, tensor), stnp.bf16_bits(self.base.f32(name))) for name, tensor in sorted(tensors.items())]",
    "save_many stores tensors before every one is checked (not atomic)",
)
m(
    "SP10",
    "state/edits.py",
    "if not (bits != base_bits).any():",
    "if False:",
    "a tensor restored to the original is stored as an empty edit",
)
m(
    "SP11",
    "kernel/edit_bridge.py",
    "saved_tensors = self.store.save_many(tensors)",
    "saved_tensors = [self.store.save_edit(name, tensor) for name, tensor in tensors.items()]",
    "save_spec saves tensor by tensor (a refusal leaves a partial edit)",
)
m(
    "SP12",
    "state/edits.py",
    "return self.edits[name] if name in self.edits else original(name)",
    "return original(name)",
    "a spec discards the current edit of the tensors it touches",
)
m(
    "SP13",
    "state/edits.py",
    "        if protected:\n            raise EditRefused(",
    "        if False:\n            raise EditRefused(",
    "a protected tensor named in a spec is loaded before it is refused",
)
m(
    "SP14",
    "state/edits.py",
    "            bits = self.check(name, tensor)\n",
    "            bits = stnp.bf16_bits(tensor)\n",
    "a spec bypasses the guard (screen measures, or save_spec stores, a refused tensor)",
)
m(
    "SP15",
    "state/specs.py",
    'or not {"tensor", "factor"} <= set(piece)',
    "",
    "a piece without a factor crashes instead of being refused",
)
m(
    "SP16",
    "kernel/runtime/kernel_worker.py",
    'value.tolist() if hasattr(value, "tolist")',
    'value.item() if hasattr(value, "item")',
    "save_spec fails on numpy index arrays",
)
m(
    "SC1",
    "service/hf.py",
    'self._applied[name] = "temporary"',
    "pass",
    "a screened candidate is not marked, so the revert skips it",
)
m(
    "SC2",
    "service/hf.py",
    "        finally:\n            self.sync(store)\n            if not self.matches(store, list(tensors)):",
    "        finally:\n            if not self.matches(store, list(tensors)):",
    "a screened candidate is never reverted",
)
m(
    "SC3",
    "service/hf.py",
    "            if not torch.equal(params[name], expected):\n                return False",
    "            if False:\n                return False",
    "a failed revert goes unnoticed",
)
m(
    "SC4",
    "service/hf.py",
    "model.requires_grad_(False)",
    "model.requires_grad_(True)",
    "the service's weights can receive gradients",
)
m(
    "SC5",
    "service/hf.py",
    "        self.poisoned = not self.matches(store, [name for name, _ in self.edit.named_parameters()])",
    "        self.poisoned = False",
    "a reset that fails to restore the copy lets the service go on",
)
m(
    "SC6",
    "service/screen.py",
    '< -settings[\n                "max_group_loss"\n            ]',
    '< -float("inf")',
    "greedy ignores the per-operation loss cap",
)
m(
    "SC7",
    "service/screen.py",
    'if trials[name]["exact_points"][0] <= best_gain:',
    "if False:",
    "greedy keeps adding without a gain",
)
m(
    "SC8",
    "tools/screen.py",
    'problem_ids(validate_on, context.dev_ids, "validate_on")',
    "validate_on",
    "screen's validation ids bypass the data firewall",
)
m(
    "SC9",
    "tools/screen.py",
    'distinct(problem_ids(problems, context.dev_ids), "problems")',
    "problems",
    "screen's problem ids bypass the data firewall",
)
m("SC10", "tools/screen.py", "if rows > MAX_ROWS:", "if False:", "screen's size cap is ignored")
m("SC11", "tools/screen.py", "            rows *= steps\n", "", "greedy steps are not counted in the size cap")
m(
    "SC12",
    "tools/screen.py",
    'tensors = specs.flat_positions(candidate["spec"], store.base.shapes)',
    "tensors = {}",
    "malformed specs are charged instead of refused free",
)
m(
    "SC13",
    "tools/screen.py",
    "            if protected:\n                raise BadRequest",
    "            if False:\n                raise BadRequest",
    "a candidate on a protected tensor is charged instead of refused free",
)
m(
    "SC14",
    "tools/screen.py",
    "if len(set(ids)) != len(ids):",
    "if False:",
    "a repeated problem id weighs twice in screen's means",
)
m(
    "SC15",
    "tools/screen.py",
    'if set(request["validate_on"]) & set(request["problems"]):',
    "if False:",
    "greedy's validation ids may overlap the ids it chooses on",
)
m(
    "SC16",
    "service/hf.py",
    "        if self.poisoned:\n            raise RuntimeError",
    "        if False:\n            raise RuntimeError",
    "a stopped service still runs edited requests",
)
m(
    "MP1",
    "setup/datapkg.py",
    '        if outside:\n            raise AssertionError(f"map',
    '        if False:\n            raise AssertionError(f"map',
    "a community map may name problems outside the agent's package",
)
m(
    "MP2",
    "setup/datapkg.py",
    "extra = set(os.listdir(out_dir)) - FILES - {MAPS}",
    "extra = set()",
    "any extra file may sit in the agent's data package",
)
m(
    "TL1",
    "context.py",
    '        if self.deadline is not None and time.monotonic() >= self.deadline:\n            return "time_limit"',
    "",
    "the time limit never closes the session",
)
m(
    "TL2",
    "context.py",
    "        self.deadline = time.monotonic() + seconds",
    "        self.deadline = None",
    "a time-limited run never starts its clock",
)
m(
    "TL3",
    "tools/dispatch.py",
    "cut_output(tool.run(context, **given)) + context.time_note()",
    "cut_output(tool.run(context, **given))",
    "the agent is never told how much time is left",
)
m(
    "TL4",
    "state/ledger.py",
    'return float("inf") if self.s["budget"] is None else self.s["budget"] - self.s["used"]',
    'return 0 if self.s["budget"] is None else self.s["budget"] - self.s["used"]',
    "a run without a call budget is closed at once",
)
m(
    "AT1",
    "tools/attribute.py",
    'ids = distinct(problem_ids(problems, context.dev_ids), "problems")',
    "ids = problems",
    "attribute's problem ids bypass the data firewall",
)
m(
    "AT2",
    "tools/attribute.py",
    "not MLP_WEIGHT.fullmatch(name) or ",
    "",
    "attribute accepts weights other than MLP projections",
)
m(
    "AT3",
    "service/attribute.py",
    "estimate = -(parameters[name] * gradient)",
    "estimate = parameters[name] * gradient",
    "the deletion estimate has the wrong sign",
)
m("AT4", "service/attribute.py", "                estimate = restricted\n", "", "the neuron restriction is ignored")
m(
    "KL1",
    "tools/forward_pass.py",
    'if validated["type"] in ("score", "kl") and self.policy.form == "exact":',
    'if validated["type"] == "score" and self.policy.form == "exact":',
    "a KL pass leaks log-probability feedback to the exact-match-only arm",
)
m(
    "KL2",
    "service/hf.py",
    "        os.makedirs(out_dir, exist_ok=True)\n        self.sync(store)\n        measured = collateral_damage",
    "        os.makedirs(out_dir, exist_ok=True)\n        measured = collateral_damage",
    "a KL pass measures a stale edit copy instead of the current edit",
)
m(
    "KG1",
    "loop.py",
    "                        keep_going -= 1\n",
    "",
    "an early reply is answered with the keep-going reminder without limit",
)
m(
    "KG2",
    "loop.py",
    "seconds > KEEP_GOING_SHARE * time_limit",
    "seconds > 0",
    "the keep-going reminder is sent however little time is left",
)
m(
    "KG3",
    "drivers/claude_agent_sdk.py",
    'failure = "result:no_model_call"',
    "failure = None",
    "a query that never reached the model (an invalid API key) counts as the agent finishing",
)
m(
    "KG4",
    "tools/screen.py",
    'candidates = read_work_json(context, candidates, "candidates", data=True)',
    'candidates = read_work_json(context, candidates, "candidates")',
    "screen cannot read candidates from /data",
)
m(
    "KG5",
    "tools/utils/texts.py",
    'roots["/data/"] = context.kernel.spec.data_dir',
    'roots["/data/"] = context.dir',
    "a /data path is read from the run folder instead of the data package",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--only")
    ap.add_argument(
        "--out",
        help="report file name under results/harness_mutation/ (default report.json for a full run, report_partial.json otherwise)",
    )
    ap.add_argument("--from-id", help="run only mutants after this id in the list (e.g. R1 for batch 2)")
    ap.add_argument("--timeout", type=float, default=150)
    a = ap.parse_args()
    mutants = M + list(forbidden_alternatives())
    if a.only:
        want = set(a.only.split(","))
        mutants = [x for x in mutants if x[0] in want]
    if a.from_id:
        ids = [x[0] for x in mutants]
        mutants = mutants[ids.index(a.from_id) :]
    bad = []
    for i, f, old, new, why in mutants:
        src = open(os.path.join(ROOT, f)).read()
        if len(spans(src, old)) != 1 or (old in new and new in src):  # the second test catches a mutant left applied
            bad.append((i, f, len(spans(src, old))))
    if bad:
        sys.exit(f"mutants whose `old` text does not occur exactly once: {bad}")
    if a.check:
        print(f"{len(mutants)} mutants, every `old` text occurs exactly once")
        return
    files = sorted({f for _, f, *_ in mutants})
    backup = {f: open(os.path.join(ROOT, f), "rb").read() for f in files}
    for f in files:
        purge_pyc(f)
    base, _, last, _ = run(sorted({t for f in files for t in BY_FILE[f]}), 900)
    if base != "survived":  # 'survived' here means the UNMUTATED suite passed
        sys.exit(f"the unmutated suite does not pass: {last}")

    def restore_and_exit(signum, frame):
        for name, content in backup.items():
            open(os.path.join(ROOT, name), "wb").write(content)
        sys.exit(130)

    signal.signal(signal.SIGTERM, restore_and_exit)  # a killed run must not leave a mutant in the source
    report = []
    try:
        for i, f, old, new, why in mutants:
            path = os.path.join(ROOT, f)
            src = backup[f].decode()
            mutated = mutate(src, old, new)
            try:
                compile(mutated, f, "exec")
            except SyntaxError as e:
                report.append(
                    {
                        "id": i,
                        "file": f,
                        "what": why,
                        "outcome": "invalid",
                        "seconds": 0,
                        "last_line": f"does not compile: {e.msg}",
                        "failing": [],
                    }
                )
                print(f"INVALID  {i:8s} {why}  (does not compile)", flush=True)
                continue
            purge_pyc(f)
            open(path, "w").write(mutated)
            try:
                outcome, secs, last, failing = run(BY_FILE[f], a.timeout)
            finally:
                open(path, "wb").write(backup[f])
                purge_pyc(f)
                sweep()
            if (
                outcome == "killed" and failing
            ):  # confirm: the failing tests must PASS on the restored code, otherwise the kill is noise (flaky)
                again, _, _, _ = run(failing, 300)
                if again != "survived":
                    outcome, last = "flaky", f"the failing tests also fail on the original code: {failing[:2]}"
                sweep()
            report.append(
                {
                    "id": i,
                    "file": f,
                    "what": why,
                    "outcome": outcome,
                    "seconds": secs,
                    "last_line": last,
                    "failing": failing[:5],
                }
            )
            print(f"{outcome.upper():9s}{i:8s} {why}  ({secs}s)", flush=True)
    finally:
        for f in files:
            open(os.path.join(ROOT, f), "wb").write(backup[f])
        sweep()
    for f in files:
        assert (
            hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest()
            == hashlib.sha256(backup[f]).hexdigest()
        )
    count = lambda o: [r["id"] for r in report if r["outcome"] == o]
    out = {
        "mutants": len(report),
        "killed": len(count("killed")) + len(count("killed-hang")),
        "survived": count("survived"),
        "invalid": count("invalid"),
        "flaky": count("flaky"),
        "report": report,
    }
    name = a.out or ("report.json" if not (a.only or a.from_id) else "report_partial.json")
    json.dump(out, open(os.path.join(ROOT, "results/harness_mutation", name), "w"), indent=1)
    print(
        f"\n{out['killed']}/{out['mutants']} killed; survivors: {out['survived']}; invalid (did not run): {out['invalid']}; flaky (kill not confirmed): {out['flaky']}"
    )


if __name__ == "__main__":
    main()
