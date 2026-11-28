"""Post-hoc evaluation of a variant of a finished run's final edit: the same edit with some tensors left out.

Scores the variant exactly as the run's own evaluation does (the standard splits, paired against the unedited model,
and the collateral texts), after checking that the service holds the intended weights. Used for the gentler variant an
agent reported but did not submit; the result is an analysis made after the run, not the run's outcome.

    uv run --no-sync python scripts/evaluate_edit_variant.py --run-dir ~/wsp_runs/agent/opus_o1 \\
        --drop model.layers.1.mlp.down_proj.weight --out ~/wsp_runs/agent/opus_o1/variant_without_L1.json
"""

import argparse
import json
import os

from wsp import model as wsp_model
from wsp.harness.evaluation.collateral import collateral_damage
from wsp.harness.evaluation.evaluator import FinalEdit, evaluate_split, standard_splits
from wsp.harness.kernel.runtime import stnp
from wsp.harness.service.hf import HFService
from wsp.synth import data as synth_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, help="a finished run folder (holds run/final and data/dev.jsonl)")
    parser.add_argument("--drop", nargs="+", required=True, help="tensor names to leave out of the final edit")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_dir = os.path.expanduser(args.run_dir)
    out = os.path.expanduser(args.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    final = FinalEdit(os.path.join(run_dir, "run"))
    missing = sorted(set(args.drop) - set(final.edits))
    if missing:
        raise SystemExit(f"not in the final edit: {missing}")
    for name in args.drop:
        del final.edits[name]
    ids = [json.loads(line)["id"] for line in open(os.path.join(run_dir, "data", "dev.jsonl"))]
    dev_by_id = {item["id"]: item for item in synth_data.load("v1", "dev")}
    items = [dev_by_id[item_id] for item_id in ids]
    service = HFService(items, model_dir=wsp_model.ensure_model())
    service.sync(final)
    params = dict(service.edit.named_parameters())
    for name, tensor in final.edits.items():
        applied = stnp.bf16_bits(params[name].detach().float().cpu().numpy())
        if stnp.sha256_bits(applied) != stnp.sha256_bits(stnp.bf16_bits(tensor)):
            raise RuntimeError(f"{name} was not applied exactly")
    splits = standard_splits(items)
    result = {
        "run_dir": run_dir,
        "dropped": args.drop,
        "kept": sorted(final.edits),
        "splits": {name: evaluate_split(service, split_items) for name, split_items in splits.items()},
        "collateral": collateral_damage(service),
    }
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps({name: result["splits"][name]["exact"] for name in result["splits"]}, indent=1))
    print(json.dumps({"collateral": result["collateral"]}, indent=1))


if __name__ == "__main__":
    main()
