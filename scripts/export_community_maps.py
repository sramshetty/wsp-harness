"""Export neuron-community maps (`neuron_communities.py` runs) as the read-only files of /data/communities.

Per map: `map.json` (how it was built, the always-on neurons, every community with its members, resolution, parent and,
where tested, its causal test results, and the practice ids each stage used) and `candidates.json` (one `screen`
candidate per community and scale: its neurons' `down_proj` columns times the scale). The ids are rebuilt from the
map's config exactly as the map script chose them, so an agent can keep them out of its HOLDOUT.

    uv run --no-sync python scripts/export_community_maps.py --out-dir ~/wsp_data/communities/gemma-3-270m-it \\
        ~/wsp_runs/communities_v3/mul_wrong ~/wsp_runs/communities_v3/mul_units ~/wsp_runs/communities_v3/all
"""

import argparse
import json
import os
import random

from wsp import model as wsp_model
from wsp.harness.interp import encoding
from wsp.synth import data as synth_data

OPERATIONS = ["add", "sub", "mul"]
SCALES = [0.0, 0.5, 1.5, 2.0]  # the scales of the community screen behind finding 28
TEST_KEYS = (
    "layers",
    "ops",
    "places",
    "engaged_test",
    "necessity_kl",
    "matched_necessity_kl",
    "random_necessity_kl",
    "necessity_pass",
    "matched_necessity_pass",
    "explained",
    "matched_explained",
)


def used_ids(config, tokenizer):
    """The practice ids the map script used, per stage, rebuilt from its config."""
    dev = synth_data.load("v1", "dev")
    random.Random(config["seed"]).shuffle(dev)
    kept = [item for item in dev if item["op"] in config["ops"]]
    test = encoding.encode_all(tokenizer, kept[: config["n_test"]])
    discovery = encoding.encode_all(tokenizer, kept[config["n_test"] : config["n_test"] + config["n_discovery"]])
    test_ids = {problem["item"]["id"] for problem in test}
    reference = []
    if config["always_on_reference"] == "diverse":
        for operation in OPERATIONS:
            items = [item for item in dev if item["op"] == operation and item["id"] not in test_ids]
            reference += [
                problem["item"]["id"] for problem in encoding.encode_all(tokenizer, items[: config["n_reference"]])
            ]
    return {
        "discovery": [problem["item"]["id"] for problem in discovery],
        "test": sorted(test_ids),
        "always_on_reference": reference,
    }


def neuron(label):
    """(layer, index) of a label such as "L7.1405"."""
    layer, index = label.lstrip("L").split(".")
    return int(layer), int(index)


def spec_of(members, factor):
    """A screen spec scaling these neurons' `down_proj` columns by `factor`."""
    columns = {}
    for label in members:
        layer, index = neuron(label)
        columns.setdefault(layer, []).append(index)
    return [
        {"tensor": f"model.layers.{layer}.mlp.down_proj.weight", "columns": sorted(indexes), "factor": factor}
        for layer, indexes in sorted(columns.items())
    ]


def export(map_dir, out_dir, tokenizer):
    config = json.load(open(os.path.join(map_dir, "config.json")))
    found = json.load(open(os.path.join(map_dir, "communities.json")))
    tested = {entry["index"]: entry for entry in found["tested"]}
    communities = []
    for index, community in enumerate(found["all"]):
        record = {
            "index": index,
            "neurons": community["neurons"],
            "size": len(community["neurons"]),
            "always_on_members": sorted(set(community["neurons"]) & set(found["always_on"])),
            "resolution": community["resolution"],
            "parent": community["parent"],
        }
        if index in tested:
            record["test"] = {key: tested[index][key] for key in TEST_KEYS if key in tested[index]}
        communities.append(record)
    settings = {
        key: config[key]
        for key in (
            "ops",
            "only",
            "places",
            "attribute_to",
            "top_k",
            "always_on",
            "min_count",
            "min_z",
            "clustering",
            "resolutions",
            "seed",
        )
        if key in config
    }
    name = os.path.basename(os.path.normpath(map_dir))
    target = os.path.join(out_dir, name)
    os.makedirs(target, exist_ok=True)
    map_record = {
        "name": name,
        "how": "MLP neurons ranked by |activation x gradient| of the gold answer digit, top-k per layer, joined when "
        "they co-occur far above chance, clustered with Leiden at several resolutions (nested: parent); tested "
        "communities have necessity and sufficiency results against matched controls",
        "settings": settings,
        "always_on": found["always_on"],
        "ids": used_ids(config, tokenizer),
        "communities": communities,
    }
    json.dump(map_record, open(os.path.join(target, "map.json"), "w"), indent=1)
    candidates = [
        {"name": f"{name}/c{community['index']}x{scale:g}", "spec": spec_of(community["neurons"], scale)}
        for community in communities
        for scale in SCALES
    ]
    json.dump(candidates, open(os.path.join(target, "candidates.json"), "w"))
    print(f"{name}: {len(communities)} communities ({len(tested)} tested), {len(candidates)} candidates")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", nargs="+", help="output folders of neuron_communities.py")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    tokenizer = wsp_model.load_tokenizer()
    for map_dir in args.maps:
        export(os.path.expanduser(map_dir), os.path.expanduser(args.out_dir), tokenizer)


if __name__ == "__main__":
    main()
