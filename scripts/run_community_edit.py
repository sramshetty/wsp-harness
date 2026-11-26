"""Carry a fixed community edit through the harness with no agent, then evaluate it like an agent's final edit.

    python scripts/run_community_edit.py --stacks ~/wsp_runs/community_stack/all_ops/stacks.json --stack greedy-9 \\
        --run-dir ~/wsp_runs/community_confirm/greedy9
    python scripts/run_community_edit.py --deletions ~/wsp_runs/weight_deletions/v2/results.json \\
        --deletion-set community/writes/first/128 --deletion-set global/reads/measured/4 \\
        --run-dir ~/wsp_runs/community_confirm/deletions132
    python scripts/run_community_edit.py --deletions ~/wsp_runs/weight_deletions/v2/results.json \\
        --deletion-set community/writes/first/128@-0.5 --deletion-set global/reads/measured/4@0.5 \\
        --run-dir ~/wsp_runs/community_confirm/scaled132

The edit scales whole `down_proj` columns (one MLP neuron each) by the fixed factors of a stack chosen on dev by
`community_stack.py`, and / or multiplies individual MLP weights named in a `weight_deletions.py` result by a factor
per set (`name@factor`; 0, i.e. deleted, when no factor is given). One `python` tool call in the sandboxed kernel loads
each affected tensor, applies the change and proposes it with `save_edit`, so the edit passes the same guard, store
and export as an agent's; then the run is finished, scored by the evaluator
(held-out, the transfer splits, a dev subset, collateral damage) and audited.

On macOS (no bubblewrap) add `--sandbox plain --unsafe-dev`: the kernel then runs unconfined, which is acceptable here
because the code it runs is this script's own fixed edit, not an agent's.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

EDIT_CODE = """
import numpy as np
FACTORS = __FACTORS__
ENTRIES = __ENTRIES__
for name in sorted(set(FACTORS) | set(ENTRIES)):
    weight = np.array(load(name), dtype=np.float32)
    for column, factor in FACTORS.get(name, []):
        weight[:, column] = weight[:, column] * factor
    flat = weight.reshape(-1)
    for position, factor in ENTRIES.get(name, []):
        flat[position] = flat[position] * factor
    print(name, save_edit(name, weight))
print("EDIT_OK", len(set(FACTORS) | set(ENTRIES)), "tensors")
"""


def sha(path: str) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> None:
    """Apply the stack through the harness, evaluate and audit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", default=None, help="stacks.json of community_stack.py")
    parser.add_argument("--stack", default=None, help="name of the stack (e.g. greedy-9)")
    parser.add_argument("--deletions", default=None, help="results.json of weight_deletions.py")
    parser.add_argument(
        "--deletion-set",
        action="append",
        default=[],
        help="a deletion set named arm/kind/mode/k, optionally @factor (default 0: deleted); repeatable",
    )
    parser.add_argument("--run-dir", required=True)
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
    if args.sandbox == "bwrap" and shutil.which("bwrap") is None:
        sys.exit("bubblewrap (bwrap) is not installed (it is Linux only); on macOS pass --sandbox plain --unsafe-dev")
    if bool(args.stacks) != bool(args.stack) or bool(args.deletions) != bool(args.deletion_set):
        sys.exit("give --stacks with --stack, and --deletions with --deletion-set")
    if not args.stack and not args.deletion_set:
        sys.exit("nothing to apply: give a stack, deletion sets, or both")

    from wsp import model as wsp_model
    from wsp.harness import kernel as harness_kernel
    from wsp.harness.audit.run_audit import audit_run
    from wsp.harness.evaluation.evaluator import evaluate_run, standard_splits
    from wsp.harness.logs import configure_logging
    from wsp.harness.service.hf import HFService
    from wsp.harness.setup import build_run, datapkg
    from wsp.harness.tools import default_tools, dispatch
    from wsp.synth import data as synth_data

    factors: dict[str, list[tuple[int, float]]] = {}
    sources: dict[str, str] = {}
    if args.stack:
        stacks_path = os.path.expanduser(args.stacks)
        sources["stacks_sha256"] = sha(stacks_path)
        stack = next(entry for entry in json.load(open(stacks_path)) if entry.get("name") == args.stack)
        for text, factor in stack["combination"].items():
            layer, neuron = (int(part) for part in text.lstrip("L").split("."))
            factors.setdefault(f"model.layers.{layer}.mlp.down_proj.weight", []).append((neuron, float(factor)))
    # tensor name -> [(flat position, factor)]; a position named by two sets keeps the first set's factor
    entries: dict[str, list[tuple[int, float]]] = {}
    if args.deletion_set:
        deletions_path = os.path.expanduser(args.deletions)
        sources["deletions_sha256"] = sha(deletions_path)
        rows = {f"{row['arm']}/{row['kind']}/{row['mode']}/{row['k']}": row for row in json.load(open(deletions_path))}
        for set_spec in args.deletion_set:
            set_name, _, factor_text = set_spec.partition("@")
            factor = float(factor_text) if factor_text else 0.0
            for tensor, position in rows[set_name]["deleted"]:
                layer_text, projection = tensor.split(".")
                key = f"model.layers.{int(layer_text.lstrip('L'))}.mlp.{projection}.weight"
                entries.setdefault(key, [])
                if all(int(position) != seen for seen, _ in entries[key]):
                    entries[key].append((int(position), factor))
    touched = sorted(set(factors) | set(entries))
    n_entries = sum(len(positions) for positions in entries.values())

    os.makedirs(run_dir)
    configure_logging(run_dir, "INFO")
    data_dir = os.path.join(run_dir, "data")
    datapkg.build(data_dir, n_problems=None, seed=0, tokenizer=wsp_model.load_tokenizer())
    ids = [json.loads(line)["id"] for line in open(os.path.join(data_dir, "dev.jsonl"))]
    dev_by_id = {item["id"]: item for item in synth_data.load("v1", "dev")}
    items = [dev_by_id[item_id] for item_id in ids]
    model_dir = wsp_model.ensure_model()
    service = HFService(items, model_dir=model_dir)
    context = build_run(
        os.path.join(run_dir, "run"),
        model_dir,
        data_dir,
        service,
        budget=1,
        dev_ids=ids,
        launcher=harness_kernel.launch_bwrap if args.sandbox == "bwrap" else harness_kernel.launch_plain,
        allow_unsafe_launcher=args.unsafe_dev,
        tools=default_tools(),
    )
    meta = {
        "args": vars(args),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "driver": "scripts/run_community_edit.py (no agent)",
        "script_sha256": sha(__file__),
        **sources,
        "stack": {"name": args.stack, "factors": factors},
        "deletions": {"sets": args.deletion_set, "weights": n_entries, "positions": entries},
        "data_version": "v1",
        "data_manifest": synth_data.manifest("v1")["files"],
    }
    json.dump(meta, open(os.path.join(run_dir, "run_meta.json"), "w"), indent=1)

    code = EDIT_CODE.replace("__FACTORS__", repr(factors)).replace("__ENTRIES__", repr(entries))
    explanation = (
        f"Apply the fixed dev-chosen edit: {sum(len(columns) for columns in factors.values())} neuron scalings and "
        f"{n_entries} single-weight scalings or deletions in {len(touched)} MLP tensors."
    )
    text = dispatch(context, "python", {"code": code, "explanation": explanation}).text
    print(text, flush=True)
    if "EDIT_OK" not in text or touched != context.store.edited():
        sys.exit("the edit was not saved as proposed (see above)")
    final = context.finish()
    summary = {**meta, "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "final": final}
    if args.eval_heldout:
        splits = standard_splits(items, eval_dev=args.eval_dev, eval_heldout=args.eval_heldout)
        result = evaluate_run(os.path.join(run_dir, "run"), service, splits)
        summary["evaluation"] = {"splits": result["splits"], "collateral": result["collateral"]}
        for name, split in result["splits"].items():
            by_op = {op: round(100 * value["exact"]["diff"], 2) for op, value in split["by_op"].items()}
            exact = split["exact"]
            print(
                f"{name}: n {exact['n']}, {100 * exact['orig']:.2f}% -> {100 * exact['edited']:.2f}%, "
                f"{100 * exact['diff']:+.2f} +/- {100 * exact['se']:.2f} pts; by op {by_op}",
                flush=True,
            )
        print(json.dumps({"collateral": result["collateral"]}, indent=1))
    json.dump(summary, open(os.path.join(run_dir, "confirm_summary.json"), "w"), indent=1, default=str)
    audit = audit_run(os.path.join(run_dir, "run"), secrets=[])
    print(json.dumps({"audit_ok": audit["ok"]}), flush=True)
    sys.exit(0 if audit["ok"] else 1)


if __name__ == "__main__":
    main()
