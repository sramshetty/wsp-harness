"""Scripted control for `screen`: run greedy-9's candidate pool through screen's greedy stacking, with no agent.

The pool is the 40 community scalings `community_stack.py` stacked into greedy-9 (finding 28); each becomes a spec of
whole `down_proj` columns. Greedy runs on the same per-operation selection halves (seed 0), with the same per-operation
loss cap (0.5 points) and step limit (15), and reports each step on the validation halves. The original measured in
float32 through activation hooks and let pieces sharing neurons at the same scale merge; screen measures the bf16
weights the evaluator uses and skips overlapping pieces, so the order may differ. Dev only.

    uv run --no-sync python scripts/screen_control.py --out-dir ~/wsp_runs/screen_control/greedy9
"""

import argparse
import json
import os
import time

from wsp import model as wsp_model
from wsp.harness.interp import encoding
from wsp.harness.service import screen
from wsp.harness.service.hf import HFService
from wsp.harness.state.edits import BaseWeights, EditStore
from wsp.synth import data as synth_data

OPERATIONS = ["add", "sub", "mul"]


def pool_candidates(stacks_path, candidates_path):
    """The stack run's pool as screen candidates, in pool order, and the pool indexes of greedy-9's path."""
    stacks = json.load(open(stacks_path))
    pool, path = stacks[-1]["pool"], stacks[-1]["greedy_path"]
    communities = json.load(open(candidates_path))
    candidates = []
    for index, entry in enumerate(pool):
        columns = {}
        for member in communities[entry["row"]["candidate"]]["members"]:
            layer, neuron = (int(part) for part in member.lstrip("L").split("."))
            columns.setdefault(layer, []).append(neuron)
        spec = [
            {
                "tensor": f"model.layers.{layer}.mlp.down_proj.weight",
                "columns": sorted(neurons),
                "factor": entry["row"]["factor"],
            }
            for layer, neurons in sorted(columns.items())
        ]
        candidates.append({"name": f"pool{index}", "spec": spec})
    return candidates, [f"pool{index}" for index in path]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", default="~/wsp_runs/community_stack/all_ops/stacks.json")
    parser.add_argument("--candidates", default="~/wsp_runs/community_edits/mul/candidates.json")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--max-group-loss", type=float, default=0.5)
    args = parser.parse_args()
    out_dir = os.path.expanduser(args.out_dir)
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists")
    started = time.time()
    candidates, original_path = pool_candidates(os.path.expanduser(args.stacks), os.path.expanduser(args.candidates))
    halves = encoding.build_halves(wsp_model.load_tokenizer(), OPERATIONS, seed=0)
    selection = [problem["item"]["id"] for operation in OPERATIONS for problem in halves[operation][0]]
    validation = [problem["item"]["id"] for operation in OPERATIONS for problem in halves[operation][1]]
    service = HFService(synth_data.load("v1", "dev"), log=lambda *_: None)
    store = EditStore(
        BaseWeights(os.path.join(wsp_model.ensure_model(), "model.safetensors")), os.path.join(out_dir, "edits")
    )
    request = {
        "type": "screen",
        "candidates": candidates,
        "problems": selection,
        "greedy": {"steps": args.steps, "max_group_loss": args.max_group_loss},
        "validate_on": validation,
    }
    shown = screen.run_screen(service, request, store, out_dir)
    result = json.load(open(os.path.join(out_dir, "results.json")))
    chosen = [step["added"] for step in result["greedy"]]
    report = {
        "args": vars(args),
        "selection_problems": len(selection),
        "validation_problems": len(validation),
        "original_greedy_9_path": original_path,
        "screen_path": chosen,
        "same_pieces": sorted(set(chosen) & set(original_path)),
        "summary": shown,
        "seconds": round(time.time() - started),
    }
    json.dump(report, open(os.path.join(out_dir, "control.json"), "w"), indent=1)
    print(json.dumps({key: report[key] for key in ("original_greedy_9_path", "screen_path", "same_pieces", "seconds")}))
    for step in shown["greedy_steps"]:
        print(step["added"], "selection", step["exact_points"], "validation", step.get("validation_exact_points"))
    print("stop:", shown["stop"])


if __name__ == "__main__":
    main()
