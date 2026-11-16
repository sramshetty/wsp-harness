"""The positive control of the improvement task: a known closed-form edit carried through the harness with no agent.

    python scripts/run_control.py --run-dir ~/wsp_runs/control/c1 [--sandbox plain --unsafe-dev]

The edit is the in-context distillation of findings 22-23 (prompts/v1/hooks_recipe_exact.md): a guarded ridge
regression moves the attention output projection of layer 10, then layer 12, toward what the model computes when four
solved examples precede the problem. Every step is a tool call an agent could make (`python` in the kernel,
`forward_pass` with hooks, `lora`), charged against the same budget and written to the same logs; then the run is
finished, evaluated on the held-out problems and audited like an agent run.

What it is for: if the control reproduces its gain and agents get less, the agents are the bottleneck; if it does not,
the harness is. It also shows how well the practice-problem measurements predict the held-out result.

Split of the practice problems: FIT (bare equations only) for the regression, TUNE measured after each layer, HOLDOUT
measured once at the end. No configuration is chosen on TUNE here (the settings are arguments), so both are unbiased."""

import argparse
import hashlib
import json
import os
import sys
import time

CHUNK = 800  # texts per teacher-forced request (the cap is 1,024)

SETUP = '''
import json, os, random
import numpy as np
W, D = os.environ.get("WSP_WORK_DIR", "/work"), os.environ.get("WSP_DATA_DIR", "/data")
CFG = json.loads(__CONFIG__)
problems = [json.loads(line) for line in open(f"{D}/dev.jsonl")]
random.Random(CFG["seed"]).shuffle(problems)
fit = [p for p in problems if p["format"] == "bare"][: CFG["n_fit"]]
operands = lambda p: p["id"].rsplit(":", 1)[0]  # the same operation and operands in another format
used = {operands(p) for p in fit}
rest = [p for p in problems if operands(p) not in used]
tune, holdout = rest[: CFG["n_tune"]], rest[CFG["n_tune"] : 2 * CFG["n_tune"]]
assert len(fit) == CFG["n_fit"] and len(holdout) == CFG["n_tune"], (len(fit), len(tune), len(holdout))
assert not ({p["id"] for p in tune} & {p["id"] for p in holdout})

def solved(p):  # one finished turn pair, without the leading <bos>
    return p["prompt"][len("<bos>"):] + p["answer"] + "<end_of_turn>\\n"

rng = random.Random(CFG["seed"] + 1)
zero, few = [], []
for index, p in enumerate(fit):
    others = rng.sample([q for k, q in enumerate(fit) if k != index], CFG["shots"])
    zero.append(p["prompt"] + p["answer"])
    few.append("<bos>" + "".join(solved(q) for q in others) + p["prompt"][len("<bos>"):] + p["answer"])
chunks = [(start, min(start + CFG["chunk"], len(fit))) for start in range(0, len(fit), CFG["chunk"])]
for c, (start, stop) in enumerate(chunks):
    json.dump(zero[start:stop], open(f"{W}/zero_{c}.json", "w"))
    json.dump(few[start:stop], open(f"{W}/few_{c}.json", "w"))
ANSWER_DIGITS = [len(p["answer"]) for p in fit]
json.dump({"fit": [p["id"] for p in fit], "tune": [p["id"] for p in tune], "holdout": [p["id"] for p in holdout]},
          open(f"{W}/split.json", "w"))

def host(path):  # a /work path of a tool result, as this kernel sees it
    return W + path[len("/work"):]

def digit_top1(folders, last_rows_only=False):
    """Share of answer digits that are the top prediction, over the request folders of all chunks."""
    hits = total = 0
    for c, folder in enumerate(folders):
        ids, top = np.load(host(folder) + "/input_ids.npy"), np.load(host(folder) + "/topk_ids.npy")[:, :, 0]
        for row, n in enumerate(ANSWER_DIGITS[chunks[c][0] : chunks[c][1]]):
            length = int((ids[row] >= 0).sum())
            hits += int((top[row, length - n - 1 : length - 1] == ids[row, length - n : length]).sum())
            total += n
    return hits / total

print(len(fit), len(tune), len(holdout), len(chunks), "CONTROL_OK")
'''

CHECK_FORMATS = """
ZERO_DIRS, FEW_DIRS = __ZERO__, __FEW__
zero_top1, few_top1 = digit_top1(ZERO_DIRS), digit_top1(FEW_DIRS)
print("answer digits that are the top prediction: zero-shot %.4f, with examples %.4f" % (zero_top1, few_top1))
assert few_top1 > zero_top1 + 0.02, "the examples do not help: the text formats are wrong"
print("CONTROL_OK")
"""

FIT_LAYER = """
LAYER, ZERO_DIRS, FEW_DIRS, FEW_HOOK = __LAYER__, __ZERO__, __FEW__, __FEW_HOOK__
keys_all, keys_digits, shift = [], [], []
for c, (zero_dir, few_dir) in enumerate(zip(ZERO_DIRS, FEW_DIRS)):
    digits = ANSWER_DIGITS[chunks[c][0] : chunks[c][1]]
    zero_rows, few_rows = np.load(host(zero_dir) + "/rows.npy"), np.load(host(few_dir) + "/rows.npy")
    zero_in, zero_out = np.load(host(zero_dir) + "/hook_0.npy"), np.load(host(zero_dir) + "/hook_1.npy")
    few_out = np.load(host(few_dir) + f"/hook_{FEW_HOOK}.npy")
    # zero-shot rows are every token: the answer digits are predicted at the n positions before the last one
    lengths = np.bincount(zero_rows[:, 0])
    n_of_row, length_of_row = np.array(digits)[zero_rows[:, 0]], lengths[zero_rows[:, 0]]
    zero_digit = (zero_rows[:, 1] >= length_of_row - 1 - n_of_row) & (zero_rows[:, 1] <= length_of_row - 2)
    # few-shot rows start at the token that predicts the first digit: the first n rows of each text
    first = np.concatenate([[0], np.cumsum(np.bincount(few_rows[:, 0]))[:-1]])
    few_digit = (np.arange(len(few_rows)) - first[few_rows[:, 0]]) < np.array(digits)[few_rows[:, 0]]
    assert zero_digit.sum() == few_digit.sum() == sum(digits)
    assert (zero_rows[zero_digit, 0] == few_rows[few_digit, 0]).all()
    keys_all.append(zero_in)
    keys_digits.append(zero_in[zero_digit])
    shift.append(few_out[few_digit] - zero_out[zero_digit])
H_all = np.concatenate(keys_all).astype(np.float64)
H = np.concatenate(keys_digits).astype(np.float64)
target = np.concatenate(shift).astype(np.float64)
covariance = H_all.T @ H_all
ridge = CFG["ridge"] * np.trace(covariance) / len(covariance)
delta = np.linalg.solve(covariance + ridge * np.eye(len(covariance)), H.T @ target).T  # [out, in]
U, S, Vt = np.linalg.svd(delta, full_matrices=False)
rank = min(CFG["rank"], len(S))
np.save(f"{W}/B_{LAYER}.npy", (U[:, :rank] * S[:rank]).astype(np.float32))
np.save(f"{W}/A_{LAYER}.npy", Vt[:rank].astype(np.float32))
low_rank = (U[:, :rank] * S[:rank]) @ Vt[:rank]
explained = 1 - ((H @ low_rank.T - target) ** 2).sum() / (target ** 2).sum()
outputs = np.concatenate([np.load(host(d) + "/hook_1.npy") for d in ZERO_DIRS]).astype(np.float64)
moved = ((H_all @ low_rank.T) ** 2).sum() / (outputs ** 2).sum()
print("layer %d: %d digit rows, %d rows in all; rank %d keeps %.3f of the change's energy"
      % (LAYER, len(H), len(H_all), rank, (S[:rank] ** 2).sum() / (S ** 2).sum()))
print("share of the shift explained on the fit rows %.3f; change of the output over all rows relative to its size %.4f"
      % (explained, moved))
print("CONTROL_OK")
"""


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-dir", help="checkpoint directory to edit (default: the pinned Gemma 3 270M IT)")
    parser.add_argument("--layers", type=int, nargs="+", default=[10, 12], help="fitted in this order")
    parser.add_argument("--n-fit", type=int, default=1600, help="bare practice problems the regression is fitted on")
    parser.add_argument("--n-tune", type=int, default=1024, help="problems in TUNE and in HOLDOUT (each)")
    parser.add_argument("--shots", type=int, default=4, help="solved examples in the few-shot texts")
    parser.add_argument("--rank", type=int, default=256, help="rank kept of each layer's change (the lora cap is 256)")
    parser.add_argument("--scale", type=float, default=1.0, help="multiplier on each layer's change")
    parser.add_argument("--ridge", type=float, default=1e-2, help="times the mean diagonal of the input covariance")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sandbox", choices=["bwrap", "plain"], default="bwrap")
    parser.add_argument("--unsafe-dev", action="store_true", help="allow the unconfined launcher (development only)")
    parser.add_argument("--eval-heldout", type=int, default=-1, help="held-out items (-1 = all, 0 = skip evaluation)")
    parser.add_argument("--eval-dev", type=int, default=1000)
    args = parser.parse_args()
    run_dir = os.path.abspath(os.path.expanduser(args.run_dir))
    if os.path.exists(run_dir):
        sys.exit(f"{run_dir} exists: a run folder is never reused")
    if args.sandbox == "plain" and not args.unsafe_dev:
        sys.exit("--sandbox plain does not confine the kernel; pass --unsafe-dev for development only")

    from wsp import model as wsp_model
    from wsp.harness import kernel as harness_kernel
    from wsp.harness.audit.run_audit import audit_run
    from wsp.harness.evaluation.evaluator import evaluate_run, standard_splits
    from wsp.harness.logs import configure_logging
    from wsp.harness.profile import ModelProfile
    from wsp.harness.service.hf import HFService
    from wsp.harness.service.requests import CAPS
    from wsp.harness.setup import build_run, datapkg
    from wsp.harness.tools import default_tools, dispatch, lora_tools
    from wsp.synth import data as synth_data

    os.makedirs(run_dir)
    configure_logging(run_dir, "INFO")
    data_dir = os.path.join(run_dir, "data")
    datapkg.build(data_dir, n_problems=None, seed=0, tokenizer=wsp_model.load_tokenizer())
    ids = [json.loads(line)["id"] for line in open(os.path.join(data_dir, "dev.jsonl"))]
    dev_by_id = {item["id"]: item for item in synth_data.load("v1", "dev")}
    items = [dev_by_id[i] for i in ids]
    model_dir = os.path.expanduser(args.model_dir) if args.model_dir else wsp_model.ensure_model()
    service = HFService(items, model_dir=model_dir)
    profile = ModelProfile.from_model_dir(model_dir)
    n_chunks = -(-args.n_fit // CHUNK)
    budget = n_chunks * (1 + len(args.layers)) + 2 * len(args.layers) + 2
    context = build_run(
        os.path.join(run_dir, "run"),
        model_dir,
        data_dir,
        service,
        budget=budget,
        dev_ids=ids,
        launcher=harness_kernel.launch_bwrap if args.sandbox == "bwrap" else harness_kernel.launch_plain,
        caps={**CAPS, "max_tokens": 256},
        allow_unsafe_launcher=args.unsafe_dev,
        tools=default_tools(hooks_profile=profile) + lora_tools(),
    )
    meta = {
        "args": vars(args),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "driver": "scripts/run_control.py (no agent)",
        "script_sha256": sha(__file__),
        "data_version": "v1",
        "data_manifest": synth_data.manifest("v1")["files"],
    }
    json.dump(meta, open(os.path.join(run_dir, "run_meta.json"), "w"), indent=1)
    steps = []

    def python(code, why, **fields):
        for name, value in fields.items():
            code = code.replace(f"__{name.upper()}__", repr(value))
        text = dispatch(context, "python", {"code": code, "explanation": why}).text
        print(text, flush=True)
        if "CONTROL_OK" not in text:
            sys.exit("a kernel step of the control failed (see above)")
        steps.append({"tool": "python", "why": why, "output": text})
        return text

    def forward(request, why):
        used = context.ledger.used
        text = dispatch(context, "forward_pass", {"request": request, "explanation": why}).text
        if context.ledger.used != used + 1:
            sys.exit(f"a forward pass of the control was not carried out: {text[:500]}")
        summary = json.load(open(os.path.join(context.dir, "requests", f"fwd_{used + 1}.done.json")))
        steps.append({"tool": "forward_pass", "why": why, "pass": used + 1, "type": request["type"]})
        return summary, f"/work/fwd_{used + 1}"

    def measure(name, split, why):
        split_ids = json.load(open(os.path.join(context.dir, "work", "split.json")))[split]
        generated, _ = forward(
            {"type": "generate", "model": "both", "problems": split_ids, "n": 1, "max_tokens": 32},
            f"Paired greedy generation on the {split} problems: {why}",
        )
        scored, _ = forward(
            {"type": "score", "model": "both", "problems": split_ids},
            f"Paired answer log-probability on the {split} problems: {why}",
        )
        result = {
            "edited_tensors": context.store.edited(),
            "paired": generated["paired"],
            "by_operation": generated["by_operation"],
            "unstopped": {which: generated[which]["failures"]["cut_at_max_tokens"] for which in ("original", "edited")},
            "paired_score": scored["paired_score"],
        }
        print(name, json.dumps({k: result[k] for k in ("paired", "unstopped", "paired_score")}), flush=True)
        return result

    config = {
        "seed": args.seed,
        "n_fit": args.n_fit,
        "n_tune": args.n_tune,
        "shots": args.shots,
        "chunk": CHUNK,
        "rank": args.rank,
        "ridge": args.ridge,
    }
    python(
        SETUP,
        "Split the practice problems into FIT, TUNE and HOLDOUT and write the zero-shot and few-shot FIT texts.",
        config=json.dumps(config),
    )
    points = [f"L{layer}.attn_out" for layer in args.layers]
    few_dirs = [
        forward(
            {
                "type": "teacher_forced",
                "model": "original",
                "texts": f"/work/few_{c}.json",
                "return": {"topk": 1},
                "positions": {"from_end_of": "= ", "count": 12},
                "hooks": [{"point": point, "action": "capture"} for point in points],
            },
            f"Few-shot FIT texts, part {c}: the attention outputs at the answer positions are the regression targets.",
        )[1]
        for c in range(n_chunks)
    ]
    measurements = {}
    for position, layer in enumerate(args.layers):
        which = "edited" if context.store.edited() else "original"
        zero_dirs = [
            forward(
                {
                    "type": "teacher_forced",
                    "model": which,
                    "texts": f"/work/zero_{c}.json",
                    "return": {"topk": 1},
                    "positions": "all",
                    "hooks": [{"point": f"L{layer}.{name}", "action": "capture"} for name in ("attn_in", "attn_out")],
                },
                f"Zero-shot FIT texts, part {c}, on the {which} model: layer {layer} attention inputs and outputs.",
            )[1]
            for c in range(n_chunks)
        ]
        if position == 0:
            python(
                CHECK_FORMATS,
                "Check the text formats: the solved examples must raise the top-1 accuracy of the answer digits.",
                zero=zero_dirs,
                few=few_dirs,
            )
        python(
            FIT_LAYER,
            f"Guarded ridge regression of the layer {layer} attention output toward the few-shot one, then an SVD.",
            layer=layer,
            zero=zero_dirs,
            few=few_dirs,
            few_hook=position,
        )
        tensor = f"model.layers.{layer}.self_attn.o_proj.weight"
        arguments = {
            "tensor": tensor,
            "a_file": f"/work/A_{layer}.npy",
            "b_file": f"/work/B_{layer}.npy",
            "scale": args.scale,
            "explanation": f"Write the fitted low-rank change of layer {layer} into its attention output projection.",
        }
        text = dispatch(context, "lora", arguments).text
        print(text, flush=True)
        if tensor not in context.store.edited():
            sys.exit("the low-rank edit of the control was refused (see above)")
        steps.append({"tool": "lora", "tensor": tensor, "output": text})
        last = position == len(args.layers) - 1
        measurements[f"tune_after_layer_{layer}"] = measure(
            f"TUNE after layer {layer}", "tune", f"the effect of the edit up to layer {layer}."
        )
        if last:
            measurements["holdout"] = measure("HOLDOUT", "holdout", "one confirmation of the finished edit.")

    final = context.finish()
    finished = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "final_edit_tensors": [t["name"] for t in final["tensors"]],
    }
    json.dump({**meta, **finished}, open(os.path.join(run_dir, "run_meta.json"), "w"), indent=1)
    summary = {
        **meta,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "passes": context.ledger.used,
        "final_edit_tensors": [tensor["name"] for tensor in final["tensors"]],
        "measurements": measurements,
        "steps": steps,
    }
    if args.eval_heldout:
        splits = standard_splits(items, eval_dev=args.eval_dev, eval_heldout=args.eval_heldout)
        result = evaluate_run(os.path.join(run_dir, "run"), service, splits)
        summary["evaluation"] = {"splits": result["splits"], "collateral": result["collateral"]}
        print(json.dumps({name: result["splits"][name]["exact"] for name in result["splits"]}, indent=1))
        print(json.dumps({"collateral": result["collateral"]}, indent=1))
    json.dump(summary, open(os.path.join(run_dir, "control_summary.json"), "w"), indent=1)
    audit = audit_run(os.path.join(run_dir, "run"), secrets=[])
    print(json.dumps(audit, indent=1))
    sys.exit(0 if audit["ok"] else 1)


if __name__ == "__main__":
    main()
