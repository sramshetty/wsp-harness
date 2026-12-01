"""Check a published run under `runs/`, and optionally score its edit again. No agent and no API key.

Always (CPU is enough): the sparse edit spec rebuilds the run's final edit bit for bit and the arithmetic data is the
data the run used; for an agent run also, the prompt matches its recorded hash and the data package the agent saw,
rebuilt from that data and the published community maps, matches the recorded hash of every file. With `--evaluate` (a
GPU): the rebuilt edit is scored as the run's own evaluation did and the exact-match gains are compared with the
published ones. Needs `scripts/replicate_data.py` to have been run once.

    uv run --no-sync python scripts/verify_run.py runs/opus-5.5-no-recipe
    uv run --no-sync python scripts/verify_run.py runs/weight-scaling --evaluate --out /tmp/rescored.json
    uv run --no-sync python scripts/verify_run.py runs/opus-5.5-no-recipe --evaluate \\
        --drop model.layers.1.mlp.down_proj.weight
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile

from wsp import model as wsp_model
from wsp import shared_runs
from wsp.harness.setup import datapkg
from wsp.synth import data as synth_data

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_json(path):
    with open(path) as file:
        return json.load(file)


def check_prompt(run, config):
    with open(os.path.join(run, "inputs", "prompt.txt"), "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    return [] if digest == config["prompt_sha256"] else ["the prompt does not match its recorded hash"]


def check_data(config):
    """The frozen splits here are the ones the run recorded."""
    here = synth_data.manifest(config["data_version"])["files"]
    return [
        f"the {split} split differs from the run's"
        for split, entry in config["data_manifest"].items()
        if here.get(split, {}).get("sha256") != entry["sha256"]
    ]


def build_data_package(config, data_dir):
    """Write the run's data package (and, for an agent given them, the community maps) to `data_dir`."""
    settings = config["settings"]
    n_problems = settings["n_problems"] or None
    datapkg.build(data_dir, n_problems=n_problems, seed=0, tokenizer=wsp_model.load_tokenizer())
    if settings.get("community_maps"):
        datapkg.add_maps(data_dir, os.path.join(ROOT, settings["community_maps"]))


def check_data_package(run, data_dir):
    """Compare each file of the rebuilt data package with the agent run's record."""
    recorded = load_json(os.path.join(run, "inputs", "data_manifest.json"))
    return [
        f"{name} differs from the file the agent saw"
        for name, digest in recorded["files"].items()
        if shared_runs.file_sha256(os.path.join(data_dir, name)) != digest
    ]


def evaluate(edit, manifest, data_dir, settings, drop):
    """Score the edit (without the tensors in `drop`) on the standard splits and on ordinary text."""
    from wsp.harness.evaluation.collateral import collateral_damage
    from wsp.harness.evaluation.evaluator import FinalEdit, evaluate_split, standard_splits, verify_applied
    from wsp.harness.service.hf import HFService

    with open(os.path.join(data_dir, "dev.jsonl")) as file:
        ids = [json.loads(line)["id"] for line in file]
    dev_by_id = {item["id"]: item for item in synth_data.load("v1", "dev")}
    items = [dev_by_id[item_id] for item_id in ids]
    service = HFService(items, model_dir=wsp_model.ensure_model())
    with tempfile.TemporaryDirectory() as run_dir:
        shared_runs.write_final(edit, manifest, run_dir)
        final = FinalEdit(run_dir)
    for name in drop:
        del final.edits[name]
    final.manifest["tensors"] = [entry for entry in final.manifest["tensors"] if entry["name"] not in drop]
    service.sync(final)
    wrong = verify_applied(service, final)
    if wrong:
        raise SystemExit(f"the edit was not applied exactly: {wrong}")
    splits = standard_splits(items, eval_dev=settings["eval_dev"], eval_heldout=settings["eval_heldout"])
    return {
        "dropped": list(drop),
        "splits": {name: evaluate_split(service, split_items) for name, split_items in splits.items()},
        "collateral": collateral_damage(service),
    }


def print_comparison(scored, published):
    print(f"\n{'split':<14}{'original':>10}{'edited':>10}{'gain':>9}{'SE':>8}{'published gain':>17}")
    for name, split in scored["splits"].items():
        exact = split["exact"]
        before = published["splits"][name]["exact"]["diff"] if published else None
        shown = f"{100 * before:+.2f}" if before is not None else "-"
        print(
            f"{name:<14}{100 * exact['orig']:>9.2f}%{100 * exact['edited']:>9.2f}%"
            f"{100 * exact['diff']:>+9.2f}{100 * exact['se']:>8.2f}{shown:>17}"
        )
    print(f"ordinary text: mean KL {scored['collateral']['kl']['mean']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", help="a run folder under runs/")
    parser.add_argument("--evaluate", action="store_true", help="score the edit again (needs a GPU)")
    parser.add_argument("--drop", nargs="+", default=[], help="with --evaluate: leave these tensors out of the edit")
    parser.add_argument("--out", help="with --evaluate: write the new scores to this JSON file")
    args = parser.parse_args()
    run = os.path.abspath(args.run)
    config = load_json(os.path.join(run, "inputs", "config.json"))
    spec = load_json(os.path.join(run, "edit", "spec.json"))
    manifest = load_json(os.path.join(run, "edit", "manifest.json"))
    unknown = sorted(set(args.drop) - {entry["name"] for entry in manifest["tensors"]})
    if unknown:
        parser.error(f"not in the final edit: {unknown}")

    model_dir = wsp_model.ensure_model()
    with tempfile.TemporaryDirectory() as data_dir:
        edit = shared_runs.rebuild_edit(spec, model_dir)
        build_data_package(config, data_dir)
        checks = {"arithmetic data": check_data(config)}
        if "prompt_sha256" in config:  # an agent run
            checks["prompt"] = check_prompt(run, config)
            checks["data package and community maps"] = check_data_package(run, data_dir)
        checks["final edit"] = shared_runs.edit_mismatches(edit, manifest, model_dir)
        for name, problems in checks.items():
            print(f"{name}: {'matches the run' if not problems else 'MISMATCH'}")
            for problem in problems:
                print(f"  {problem}")
        if any(checks.values()):
            sys.exit(1)
        if not args.evaluate:
            return
        scored = evaluate(edit, manifest, data_dir, config["settings"], args.drop)
    published = None if args.drop else load_json(os.path.join(run, "results", "evaluation.json"))
    print_comparison(scored, published)
    if args.out:
        with open(args.out, "w") as file:
            json.dump(scored, file, indent=1)


if __name__ == "__main__":
    main()
