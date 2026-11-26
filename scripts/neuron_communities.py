"""Neuron communities for arithmetic in Gemma 3 270M, after Goodfire's community discovery (arXiv 2611.23112).

Pipeline (offline; no agent, no weight change):
  1. Units: one per answer digit of a dev problem (the position that predicts that digit, teacher-forced). Score every
     MLP neuron (the input of `down_proj`) by |activation x gradient of a log-probability| at that position, and keep
     the top-k per layer. The target is the gold digit (default: what supports the right answer) or the model's top
     prediction (the paper's choice). Units can be restricted to some operations, digit places, or digits the model
     gets right or wrong, to make the communities smaller.
  2. Graph: neurons are nodes; an edge joins two neurons whose top-k co-occurrence count is far above what independence
     predicts (z-score of the count). "Always-on" neurons stay in the graph by default, as in the paper, and are marked
     in each community; `--always-on-mode drop` removes them first. As in the paper, always-on means frequent on
     diverse input: in the top-k of more than a set share of units in each of add, sub, mul and ordinary text
     (`--always-on-reference slice` counts it on the slice's own units instead, which also catches the slice's core).
  3. Communities: Leiden with the Constant Potts Model (the paper's method) or Louvain modularity, at several
     resolutions from coarse to fine. Every size is kept unless `--max-size` is set. Each community records the
     coarser-level community holding most of its members, so a large community can be read through its parts.
  4. Tests on disjoint test problems, on the units where a community is engaged, each against layer-matched random
     sets and a frequency-matched control (same layers, neurons as often in the top-k but not grouped):
       - necessity: zero the community (and, separately, its members that are not always-on): graded KL of the digit
         distribution, change of the gold log-prob, and the share of units with KL >= tau_N;
       - sufficiency, by subspan as in the paper: for each contiguous run S of the community's ordered layers, a unit
         is explained when zeroing the community in S is necessary (KL >= tau_N), zeroing all of S except the always-on
         neurons is necessary (KL >= tau_N), and zeroing all of S except the community and the always-on neurons
         keeps the prediction (KL <= tau_S); `--sufficiency full` instead zeroes all the community's layers at once;
       - specificity: necessity on units where the community is not engaged.
Raw arrays go to `--out-dir` (outside the repo); copy `summary.txt`, `communities.json` and `config.json` to `results/`
for a real run.

Usage:
    uv run --no-sync python scripts/neuron_communities.py --out-dir ~/wsp_runs/communities/all
    uv run --no-sync python scripts/neuron_communities.py --ops mul --only wrong \\
        --out-dir ~/wsp_runs/communities/mul_wrong
"""

import argparse
import json
import os
import random
import statistics
import time
from collections import Counter
from typing import Any

import networkx as nx
import numpy as np

from wsp import model as wsp_model
from wsp.harness.evaluation import collateral
from wsp.synth import data as synth_data
from wsp.harness.interp import attribution, community_map, encoding, neuron_edits, screening

OPS = ("add", "sub", "mul")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="folder for the raw arrays and the summary (outside the repo)")
    parser.add_argument("--n-discovery", type=int, default=2000, help="dev problems used to build the graph")
    parser.add_argument("--n-test", type=int, default=600, help="disjoint dev problems used for the tests")
    parser.add_argument("--ops", nargs="+", choices=OPS, default=list(OPS), help="operations to keep")
    parser.add_argument("--places", type=int, nargs="+", default=None, help="digit places to keep (0 = units digit)")
    parser.add_argument("--only", choices=("all", "right", "wrong"), default="all", help="keep digits by correctness")
    parser.add_argument(
        "--attribute-to", choices=("gold", "top"), default="gold", help="attribute the gold digit or the top prediction"
    )
    parser.add_argument("--top-k", type=int, default=5, help="neurons kept per layer and unit")
    parser.add_argument(
        "--always-on", type=float, default=0.2, help="neurons in the top-k of more than this share are always-on"
    )
    parser.add_argument(
        "--always-on-reference",
        choices=("diverse", "slice"),
        default="diverse",
        help="count always-on on a diverse reference set (frequent in every operation and in ordinary text) or on the "
        "slice's own units",
    )
    parser.add_argument(
        "--n-reference", type=int, default=300, help="dev problems per operation in the diverse reference set"
    )
    parser.add_argument(
        "--always-on-mode", choices=("keep", "drop"), default="keep", help="keep always-on neurons in the graph or drop"
    )
    parser.add_argument("--min-count", type=int, default=5, help="minimum co-occurrence count for an edge")
    parser.add_argument("--min-z", type=float, default=8.0, help="minimum co-occurrence z-score for an edge")
    parser.add_argument("--clustering", choices=("leiden", "louvain"), default="leiden", help="community method")
    parser.add_argument(
        "--resolutions", type=float, nargs="+", default=None, help="resolutions, coarse to fine (default per method)"
    )
    parser.add_argument("--max-size", type=int, default=0, help="largest community kept (0 = no limit)")
    parser.add_argument("--engage-share", type=float, default=0.25, help="share of members in a unit's top-k to engage")
    parser.add_argument("--n-tested", type=int, default=30, help="communities tested, spread over the size bins")
    parser.add_argument("--units-per-test", type=int, default=60, help="engaged test units per community")
    parser.add_argument("--n-random", type=int, default=3, help="random sets per community")
    parser.add_argument(
        "--sufficiency", choices=("subspan", "full"), default="subspan", help="how sufficiency is tested"
    )
    parser.add_argument("--max-span-layers", type=int, default=4, help="longest subspan, in community layers")
    parser.add_argument(
        "--span-max-size", type=int, default=128, help="larger communities skip the subspan search (cost)"
    )
    parser.add_argument("--tau-necessity", type=float, default=0.7, help="KL at or above which ablation is necessary")
    parser.add_argument("--tau-sufficiency", type=float, default=0.2, help="KL at or below which a set is sufficient")
    parser.add_argument(
        "--ablate-at", choices=("all", "digit"), default="all", help="zero at every position or only the digit's"
    )
    parser.add_argument("--batch-size", type=int, default=16, help="sequences per forward pass")
    parser.add_argument("--mark", nargs="+", default=[], help="neurons (e.g. L8.1240) to locate in the communities")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.resolutions is None:
        args.resolutions = community_map.DEFAULT_RESOLUTIONS[args.clustering]
    return args


# ---------------------------------------------------------------------------------------------------------------------
# Problems and units
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Attribution
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Graph and communities
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Control sets and subspans
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Build the community map and run the tests."""
    args = parse_args()
    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    lines: list[str] = []

    def report(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    tokenizer = wsp_model.load_tokenizer()
    model = wsp_model.load_model(dtype="float32")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    width = model.model.layers[0].mlp.down_proj.in_features
    layer_count = len(model.model.layers)

    dev = synth_data.load("v1", "dev")
    random.Random(args.seed).shuffle(dev)
    kept_items = [item for item in dev if item["op"] in args.ops]
    test_problems = encoding.encode_all(tokenizer, kept_items[: args.n_test])
    discovery_problems = encoding.encode_all(tokenizer, kept_items[args.n_test : args.n_test + args.n_discovery])

    # ---- attribution and graph
    print(f"attributing {len(discovery_problems)} discovery and {len(test_problems)} test problems", flush=True)
    discovery_units = attribution.select_units(
        attribution.attribute(model, discovery_problems, args.top_k, args.attribute_to), discovery_problems, args
    )
    test_units = attribution.select_units(
        attribution.attribute(model, test_problems, args.top_k, args.attribute_to), test_problems, args
    )
    discovery_sets = attribution.neuron_sets(discovery_units, width)
    test_sets = attribution.neuron_sets(test_units, width)
    slice_frequent = community_map.frequent_neurons(discovery_sets, args.always_on)
    if args.always_on_reference == "slice":
        always_on = slice_frequent
    else:
        test_item_ids = {id(problem["item"]) for problem in test_problems}
        reference_groups = {}
        for operation in OPS:
            items = [item for item in dev if item["op"] == operation and id(item) not in test_item_ids]
            problems = encoding.encode_all(tokenizer, items[: args.n_reference])
            reference_groups[operation] = attribution.neuron_sets(
                attribution.attribute(model, problems, args.top_k, "gold"), width
            )
        text_problems = encoding.text_units(tokenizer, collateral.TEXTS)
        reference_groups["text"] = attribution.neuron_sets(
            attribution.attribute(model, text_problems, args.top_k, "gold"), width
        )
        always_on = community_map.frequent_in_every_group(reference_groups, args.always_on)
    always_on_set = set(always_on)
    graph = community_map.build_graph(
        discovery_sets, always_on, args.always_on_mode == "drop", args.min_count, args.min_z
    )
    communities = community_map.find_communities(graph, args.clustering, args.resolutions, args.max_size, args.seed)
    sizes = [len(community["members"]) for community in communities]
    report(
        f"units: {len(discovery_units)} discovery, {len(test_units)} test (ops {args.ops}, places {args.places}, "
        f"digits {args.only}, attribution to {args.attribute_to}); top-{args.top_k} per layer over {layer_count} layers"
    )
    report(
        f"graph: {graph.number_of_nodes()} neurons, {graph.number_of_edges()} edges; always-on (reference "
        f"{args.always_on_reference}, {args.always_on_mode}, {len(always_on)}): "
        f"{[community_map.label(neuron, width) for neuron in always_on]}"
    )
    report(
        f"frequent in the slice (top-k of >{args.always_on:g} of discovery units): {len(slice_frequent)}, of which "
        f"{sum(neuron in always_on_set for neuron in slice_frequent)} always-on and "
        f"{sum(graph.has_node(neuron) for neuron in slice_frequent)} in the graph"
    )
    report(
        f"communities ({args.clustering}, resolutions {args.resolutions}): {len(communities)} "
        f"(sizes, largest first: {sorted(sizes, reverse=True)[:20]}{' ...' if len(sizes) > 20 else ''})"
    )
    for resolution in args.resolutions:
        at_level = [
            size for community, size in zip(communities, sizes, strict=True) if community["resolution"] == resolution
        ]
        if at_level:
            report(
                f"  resolution {resolution:g}: {len(at_level)} new communities, median size "
                f"{statistics.median(at_level):g}, largest {max(at_level)}"
            )
    report(
        "  by size bin: "
        + ", ".join(
            f"{community_map.bin_label(index)}: {sum(community_map.size_bin(size) == index for size in sizes)}"
            for index in range(len(community_map.SIZE_BINS))
        )
    )
    component_sizes = sorted((len(component) for component in nx.connected_components(graph)), reverse=True)
    report(f"connected components (largest first): {component_sizes[:10]}")
    for text in args.mark:
        neuron = community_map.parse_label(text, width)
        holders = [
            f"#{index} (size {sizes[index]}, resolution {community['resolution']:g})"
            for index, community in enumerate(communities)
            if neuron in community["members"]
        ]
        state = "always-on" if neuron in always_on_set else "not always-on"
        state += ", frequent in the slice" if neuron in slice_frequent else ""
        in_graph = "in graph" if graph.has_node(neuron) else "not in graph"
        report(f"  {text}: {state}, {in_graph}; in {len(holders)} communities: {holders[:8]}")

    # ---- engagement on held-apart test units
    engagement = []
    for community in communities:
        members = community["members"]
        on_discovery = sum(
            community_map.engaged(members, unit_set, args.engage_share, always_on_set) for unit_set in discovery_sets
        )
        on_test = [
            index
            for index, unit_set in enumerate(test_sets)
            if community_map.engaged(members, unit_set, args.engage_share, always_on_set)
        ]
        engagement.append((on_discovery, on_test))
    order = sorted(range(len(communities)), key=lambda index: -engagement[index][0])
    candidates = [index for index in order if len(engagement[index][1]) >= 10]
    tested = community_map.choose_tested(candidates, sizes, args.n_tested)
    covered = {unit for index in tested for unit in engagement[index][1]}
    report(f"test units engaging at least one tested community: {len(covered)}/{len(test_units)}")

    # ---- tests
    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.batch_size)
    span_tester = None
    generator = random.Random(args.seed)
    frequency = Counter(neuron for unit_set in discovery_sets for neuron in unit_set)
    control_excluded = always_on if args.always_on_mode == "drop" else []
    base = community_map.reference_log_probs(ablator, test_problems, test_units)
    tau_n = args.tau_necessity
    if args.sufficiency == "subspan":
        span_tester = community_map.SpanTester(ablator, test_problems, test_units, base, always_on_set, width, args)
    report(
        f"per community: size (always-on members) | layers | engaged units (discovery/test) | ops | share right | "
        f"necessity KL community / without always-on / random / frequency-matched | share KL>={tau_n:g} community / "
        f"matched | gold log-prob change community / random | off-target KL | sufficiency: "
        + (
            "share explained by a subspan community / matched (spans; share of unit-spans whose layers are necessary)"
            if args.sufficiency == "subspan"
            else "KL over all the community's layers community / random / matched (lower = more sufficient)"
        )
    )

    def measure_kl(unit_ids: list[int], zeroed: list[int]) -> tuple[list[float], list[float]]:
        return community_map.measure(ablator, test_problems, test_units, unit_ids, base, zeroed, args.ablate_at)

    def spared_complement(members: list[int]) -> list[int]:
        return community_map.complement_in_layers(
            sorted({neuron // width for neuron in members}), set(members) | always_on_set, width
        )

    records = []
    explained_units: set[int] = set()
    explained_units_matched: set[int] = set()
    for index in tested:
        community = communities[index]["members"]
        core = community_map.core_members(community, always_on_set)
        engaged_ids = list(engagement[index][1])
        generator.shuffle(engaged_ids)
        engaged_ids = engaged_ids[: args.units_per_test]
        engaged_lookup = set(engaged_ids)
        others = [unit_id for unit_id in range(len(test_units)) if unit_id not in engaged_lookup]
        off_target = generator.sample(others, min(len(engaged_ids), len(others)))
        necessity_kl, necessity_gold = measure_kl(engaged_ids, community)
        off_kl, _ = measure_kl(off_target, community)
        full_sufficiency_kl: list[float] = []
        if args.sufficiency == "full":
            full_sufficiency_kl, _ = measure_kl(engaged_ids, spared_complement(community))
        random_necessity_kl, random_gold, random_sufficiency_kl = [], [], []
        for _ in range(args.n_random):
            control = community_map.layer_matched_random(community, control_excluded, width, generator)
            kl_values, gold_values = measure_kl(engaged_ids, control)
            random_necessity_kl.extend(kl_values)
            random_gold.extend(gold_values)
            if args.sufficiency == "full":
                random_sufficiency_kl.extend(measure_kl(engaged_ids, spared_complement(control))[0])
        matched = community_map.frequency_matched(community, control_excluded, frequency, width, generator)
        matched_necessity_kl, _ = measure_kl(engaged_ids, matched)
        core_necessity_kl = measure_kl(engaged_ids, core)[0] if core and len(core) < len(community) else necessity_kl
        operations = Counter(test_problems[test_units[unit_id]["problem"]]["item"]["op"] for unit_id in engaged_ids)
        places = Counter(test_units[unit_id]["place"] for unit_id in engaged_ids)
        record: dict[str, Any] = {
            "index": index,
            "neurons": [community_map.label(neuron, width) for neuron in community],
            "always_on_members": [
                community_map.label(neuron, width) for neuron in community if neuron in always_on_set
            ],
            "resolution": communities[index]["resolution"],
            "parent": communities[index]["parent"],
            "parent_share": communities[index]["parent_share"],
            "layers": sorted({neuron // width for neuron in community}),
            "engaged_discovery": engagement[index][0],
            "engaged_test": len(engagement[index][1]),
            "measured_units": len(engaged_ids),
            "ops": dict(operations),
            "places": dict(places),
            "share_right": sum(test_units[unit_id]["right"] for unit_id in engaged_ids) / len(engaged_ids),
            "necessity_kl": screening.mean_se(necessity_kl),
            "core_necessity_kl": screening.mean_se(core_necessity_kl),
            "random_necessity_kl": screening.mean_se(random_necessity_kl),
            "matched_necessity_kl": screening.mean_se(matched_necessity_kl),
            "necessity_pass": screening.share_at_least(necessity_kl, tau_n),
            "matched_necessity_pass": screening.share_at_least(matched_necessity_kl, tau_n),
            "random_necessity_pass": screening.share_at_least(random_necessity_kl, tau_n),
            "necessity_gold": screening.mean_se(necessity_gold),
            "random_necessity_gold": screening.mean_se(random_gold),
            "off_target_kl": screening.mean_se(off_kl),
        }
        if args.sufficiency == "full":
            matched_sufficiency_kl, _ = measure_kl(engaged_ids, spared_complement(matched))
            record["sufficiency_kl"] = screening.mean_se(full_sufficiency_kl)
            record["random_sufficiency_kl"] = screening.mean_se(random_sufficiency_kl)
            record["matched_sufficiency_kl"] = screening.mean_se(matched_sufficiency_kl)
            sufficiency_text = (
                f"{record['sufficiency_kl'][0]:.3f} / {record['random_sufficiency_kl'][0]:.3f} / "
                f"{record['matched_sufficiency_kl'][0]:.3f}"
            )
        elif span_tester is not None and len(community) <= args.span_max_size:
            spans = span_tester.run(community, engaged_ids)
            spans_matched = span_tester.run(matched, engaged_ids)
            explained_units.update(
                unit_id for unit_id, flag in zip(engaged_ids, spans["explained"], strict=True) if flag
            )
            explained_units_matched.update(
                unit_id for unit_id, flag in zip(engaged_ids, spans_matched["explained"], strict=True) if flag
            )
            record["explained"] = sum(spans["explained"]) / len(engaged_ids)
            record["matched_explained"] = sum(spans_matched["explained"]) / len(engaged_ids)
            record["spans"] = spans["spans"]
            record["gated_share"] = spans["gated_share"]
            gated_best = [value for value in spans["best_sufficiency"] if value is not None]
            record["best_sufficiency_kl"] = screening.mean_se(gated_best) if gated_best else None
            sufficiency_text = (
                f"{record['explained']:.2f} / {record['matched_explained']:.2f} "
                f"({spans['spans']}; {spans['gated_share']:.2f})"
            )
        else:
            sufficiency_text = f"skipped (size > {args.span_max_size})"
        records.append(record)
        layers_text = f"L{record['layers'][0]}-L{record['layers'][-1]}"
        ops_text = ",".join(f"{name}:{count}" for name, count in sorted(operations.items()))
        report(
            f"  {len(community):3d} ({len(record['always_on_members'])}) | {layers_text:7s} | "
            f"{record['engaged_discovery']:5d}/{record['engaged_test']:4d} | "
            f"{ops_text:22s} | {record['share_right']:.2f} | "
            f"{record['necessity_kl'][0]:.3f}±{record['necessity_kl'][1]:.3f} / "
            f"{record['core_necessity_kl'][0]:.3f} / "
            f"{record['random_necessity_kl'][0]:.3f}±{record['random_necessity_kl'][1]:.3f} / "
            f"{record['matched_necessity_kl'][0]:.3f}±{record['matched_necessity_kl'][1]:.3f} | "
            f"{record['necessity_pass']:.2f} / {record['matched_necessity_pass']:.2f} | "
            f"{record['necessity_gold'][0]:+.3f} / {record['random_necessity_gold'][0]:+.3f} | "
            f"{record['off_target_kl'][0]:.3f} | {sufficiency_text} | places {dict(sorted(places.items()))}"
        )
    ablator.close()

    # ---- size bins and coverage
    report("by size bin: tested | median necessity KL community / matched | mean share explained community / matched")
    for bin_index in range(len(community_map.SIZE_BINS)):
        in_bin = [record for record in records if community_map.size_bin(len(record["neurons"])) == bin_index]
        if not in_bin:
            report(f"  {community_map.bin_label(bin_index):7s}: none tested")
            continue
        explained_records = [record for record in in_bin if "explained" in record]
        explained_text = (
            f"{statistics.mean(record['explained'] for record in explained_records):.2f} / "
            f"{statistics.mean(record['matched_explained'] for record in explained_records):.2f}"
            if explained_records
            else "n/a"
        )
        report(
            f"  {community_map.bin_label(bin_index):7s}: {len(in_bin):3d} | "
            f"{statistics.median(record['necessity_kl'][0] for record in in_bin):.3f} / "
            f"{statistics.median(record['matched_necessity_kl'][0] for record in in_bin):.3f} | {explained_text}"
        )
    if args.sufficiency == "subspan":
        report(
            f"coverage: test units explained by at least one tested community {len(explained_units)}/{len(test_units)} "
            f"({len(explained_units) / max(1, len(test_units)):.3f}); by its frequency-matched control "
            f"{len(explained_units_matched)}/{len(test_units)} "
            f"({len(explained_units_matched) / max(1, len(test_units)):.3f})"
        )

    # ---- outputs
    report(f"elapsed {time.time() - started:.0f} s")
    config = {**vars(args), "out_dir": out_dir, "model_revision": "pinned by wsp.model", "data": "synth v1 dev"}
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump(config, handle, indent=1)
    with open(os.path.join(out_dir, "communities.json"), "w") as handle:
        json.dump(
            {
                "always_on": [community_map.label(neuron, width) for neuron in always_on],
                "all": [
                    {
                        "neurons": [community_map.label(neuron, width) for neuron in community["members"]],
                        "resolution": community["resolution"],
                        "parent": community["parent"],
                        "parent_share": community["parent_share"],
                    }
                    for community in communities
                ],
                "tested": records,
            },
            handle,
            indent=1,
        )
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    np.savez_compressed(
        os.path.join(out_dir, "units.npz"),
        discovery_neurons=np.stack([unit["neurons"] for unit in discovery_units]),
        discovery_meta=np.array(
            [(unit["problem"], unit["place"], unit["right"], unit["gold_log_prob"]) for unit in discovery_units]
        ),
        test_neurons=np.stack([unit["neurons"] for unit in test_units]),
        test_meta=np.array(
            [(unit["problem"], unit["place"], unit["right"], unit["gold_log_prob"]) for unit in test_units]
        ),
    )
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
