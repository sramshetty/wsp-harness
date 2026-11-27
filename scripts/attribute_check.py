"""Acceptance check for `attribute`: does it reproduce the first-order ranking behind the 132-weight edit (finding 29)?

On the unedited model (as `weight_deletions.py` ranked them: no base stack), `attribute` ranks the `down_proj` entries
of greedy-9's 25 neurons on the pooled selection halves of add, sub and mul (seed 0), and its top 128 is compared with
the 128 entries the script chose (`community/writes/first/128`). Both rank in float32. Dev only.

    uv run --no-sync python scripts/attribute_check.py --out-dir ~/wsp_runs/attribute_check
"""

import argparse
import json
import os

from wsp import model as wsp_model
from wsp.harness.interp import encoding
from wsp.harness.service.hf import HFService
from wsp.harness.state.edits import BaseWeights, EditStore
from wsp.synth import data as synth_data

OPERATIONS = ["add", "sub", "mul"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", default="~/wsp_runs/community_stack/all_ops/stacks.json")
    parser.add_argument("--deletions", default="~/wsp_runs/weight_deletions/v2/results.json")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    out_dir = os.path.expanduser(args.out_dir)
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists")
    stack = next(entry for entry in json.load(open(os.path.expanduser(args.stacks))) if entry.get("name") == "greedy-9")
    layers = sorted({int(label.split(".")[0].lstrip("L")) for label in stack["combination"]})
    rows = json.load(open(os.path.expanduser(args.deletions)))
    chosen = next(
        row for row in rows if (row["arm"], row["kind"], row["mode"], row["k"]) == ("community", "writes", "first", 128)
    )
    script_entries = {
        (f"model.layers.{int(tensor.split('.')[0].lstrip('L'))}.mlp.down_proj.weight", int(position))
        for tensor, position in chosen["deleted"]
    }
    halves = encoding.build_halves(wsp_model.load_tokenizer(), OPERATIONS, seed=0)
    selection = [problem["item"]["id"] for operation in OPERATIONS for problem in halves[operation][0]]
    service = HFService(synth_data.load("v1", "dev"), log=lambda *_: None)
    store = EditStore(
        BaseWeights(os.path.join(wsp_model.ensure_model(), "model.safetensors")), os.path.join(out_dir, "edits")
    )
    request = {
        "type": "attribute",
        "problems": selection[:3000],
        "top": 128,
        "tensors": [f"model.layers.{layer}.mlp.down_proj.weight" for layer in layers],
        "neurons": sorted(stack["combination"]),
    }
    service.attribute(request, store, os.path.join(out_dir, "attribute"))
    tool_entries = {
        (row["tensor"], row["entry"]) for row in json.load(open(os.path.join(out_dir, "attribute", "top.json")))
    }
    report = {
        "problems": len(request["problems"]),
        "script_top128": len(script_entries),
        "tool_top128": len(tool_entries),
        "overlap": len(script_entries & tool_entries),
    }
    json.dump(report, open(os.path.join(out_dir, "check.json"), "w"), indent=1)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
