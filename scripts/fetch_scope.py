"""Build the artifact folder for the interpretation tools: the Gemma Scope 2 files for one model, with a manifest.

Downloads `config.json` and `params.safetensors` of the chosen residual SAEs and skip-transcoders (revision pinned
in the manifest), places them under --root and records SHA-256 hashes. With --calibrate it also runs the unedited
model on 200 dev prompts and stores each entry's reconstruction quality, so the tools can show an agent what a
healthy model looks like.

    python scripts/fetch_scope.py                              # default: all 18 layers, width 16k, L0 big
    python scripts/fetch_scope.py --calibrate                  # and measure reference fidelity (needs the GPU)
"""

import argparse
import json
import os
import random
import shutil

from huggingface_hub import HfApi, hf_hub_download

from wsp.harness.interp.artifacts import MANIFEST, sha256_file

REPO = "google/gemma-scope-2-270m-it"
MODEL_ID = "google/gemma-3-270m-it"
DEFAULT_ROOT = "~/wsp_data/scope/google--gemma-3-270m-it"
FILES = ("config.json", "params.safetensors")


def folder(kind, layer, width, l0, family):
    """Folder of one file set inside the Hugging Face repo. family: `all` (every layer; L0 small or big) or `subset`
    (layers 5, 9, 12, 15; L0 small, medium or big)."""
    suffix = "_all" if family == "all" else ""
    if kind == "sae":
        return f"resid_post{suffix}/layer_{layer}_width_{width}_l0_{l0}"
    return f"transcoder{suffix}/layer_{layer}_width_{width}_l0_{l0}_affine"


def place(source, destination):
    """Hard-link (same disk) or copy a cached file into the artifact folder."""
    if os.path.exists(destination):
        os.remove(destination)
    try:
        os.link(os.path.realpath(source), destination)
    except OSError:
        shutil.copyfile(source, destination)


def fetch(root, layers, width, l0, family):
    """Download the file sets and return the manifest entries (without reference numbers)."""
    entries = []
    for kind in ("sae", "transcoder"):
        for layer in layers:
            remote = folder(kind, layer, width, l0, family)
            directory = remote.replace("resid_post", "resid").replace("/", "_")
            target = os.path.join(root, directory)
            os.makedirs(target, exist_ok=True)
            for name in FILES:
                place(hf_hub_download(REPO, f"{remote}/{name}"), os.path.join(target, name))
            config = json.load(open(os.path.join(target, "config.json")))
            entries.append(
                {
                    "kind": kind,
                    "layer": layer,
                    "width": config["width"],
                    "l0": l0,
                    "skip": bool(config.get("affine_connection")),
                    "hook_in": config["hf_hook_point_in"],
                    "hook_out": config["hf_hook_point_out"],
                    "directory": directory,
                    "source_path": remote,
                    "sha256": {name: sha256_file(os.path.join(target, name)) for name in FILES},
                }
            )
            assert config["model_name"] == MODEL_ID, config["model_name"]
            print("fetched", remote)
    return entries


def calibrate(root, entries, n_prompts=200):
    """Measure explained variance and relative error of every entry on the unedited model's arithmetic prompts."""
    import torch

    from wsp import model as wsp_model
    from wsp.harness.interp.artifacts import ScopeArtifacts
    from wsp.harness.interp.capture import capture_activations
    from wsp.synth import data as synth_data
    from wsp.synth import score as synth_score

    tokenizer = wsp_model.load_tokenizer()
    model = wsp_model.load_model("cuda")
    dev = synth_data.load("v1", "dev")
    random.Random(0).shuffle(dev)
    digit_ids = tokenizer.convert_tokens_to_ids(list("0123456789"))
    token_ids = [
        tokenizer(synth_score.render(tokenizer, item, "prefill"), add_special_tokens=True)["input_ids"]
        + [digit_ids[int(character)] for character in item["answer"]]
        for item in dev[:n_prompts]
    ]
    layers = sorted({entry["layer"] for entry in entries})
    captured = capture_activations(model, token_ids, layers, ("resid", "mlp_in", "mlp_out"))
    artifacts = ScopeArtifacts(root, verify=False)
    for entry in entries:
        scope = artifacts.load(entry["kind"], entry["layer"], "cuda")
        site_in = "resid" if entry["kind"] == "sae" else "mlp_in"
        site_out = "resid" if entry["kind"] == "sae" else "mlp_out"
        targets = torch.cat([t[2:] for t in captured[(site_out, entry["layer"])]])  # skip the two BOS tokens
        inputs = torch.cat([t[2:] for t in captured[(site_in, entry["layer"])]])
        with torch.no_grad():
            rebuilt = scope.reconstruct(inputs.to("cuda")).cpu()
            l0 = float((scope.encode(inputs.to("cuda")) > 0).float().sum(-1).mean())
        error = ((targets - rebuilt) ** 2).sum()
        entry["reference"] = {
            "explained_variance": round(float(1 - error / ((targets - targets.mean(0)) ** 2).sum()), 4),
            "relative_error": round(float(error.sqrt() / targets.pow(2).sum().sqrt()), 4),
            "mean_active_features": round(l0, 1),
            "prompts": n_prompts,
        }
        print(entry["kind"], entry["layer"], entry["reference"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--family", choices=["all", "subset"], default="all", help="all 18 layers, or layers 5 9 12 15")
    parser.add_argument("--layers", type=int, nargs="+", default=None, help="default: every layer of the family")
    parser.add_argument("--width", default="16k")
    parser.add_argument("--l0", default="big", help="the all-layer family has small and big only")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    root = os.path.abspath(os.path.expanduser(args.root))
    os.makedirs(root, exist_ok=True)
    layers = args.layers or (list(range(18)) if args.family == "all" else [5, 9, 12, 15])
    entries = fetch(root, layers, args.width, args.l0, args.family)
    manifest = {
        "model_id": MODEL_ID,
        "source_repo": REPO,
        "source_revision": HfApi().model_info(REPO).sha,
        "entries": entries,
    }
    json.dump(manifest, open(os.path.join(root, MANIFEST), "w"), indent=1)
    if args.calibrate:
        calibrate(root, entries)
        json.dump(manifest, open(os.path.join(root, MANIFEST), "w"), indent=1)
    print("manifest:", os.path.join(root, MANIFEST), "|", len(entries), "entries")


if __name__ == "__main__":
    main()
