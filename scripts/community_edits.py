"""Neuron-level improvement screen: scale whole neuron communities up or down and see whether arithmetic improves.

Offline; no agent. Scaling a neuron's activation is the same edit as scaling its `down_proj` column.
  1. Candidates: every community of 2 to `--max-size` neurons from one or more `neuron_communities.py` runs.
  2. Problems: the dev problems of the runs' operations, split at random into a selection half and a validation half.
  3. Screen (selection half): each candidate at each scale (0 = zeroed, < 1 down, > 1 up). Teacher-forced: the change of
     the gold digit's log-prob (all digits, and the digits the base model gets right or wrong) and of the exact rate
     (every digit of a problem is the model's top prediction), paired per problem.
  4. Validation half, for the best `--n-top` candidates (each at its best scale): the same edit, layer-matched random
     sets, a frequency-matched set (neurons of the same layers as often in the top-k, not grouped) and a top-attribution
     set (the most frequent neurons of the same layers outside the community), all scaled alike; plus collateral damage
     on ordinary text (mean KL of the next-token distribution).
The best of many candidates on the selection half is inflated by chance; only the validation half is evidence, and a
gain there still needs one confirmation on held-out (not read here).

Usage:
    uv run --no-sync python scripts/community_edits.py \\
        --communities ~/wsp_runs/communities_v3/mul_wrong ~/wsp_runs/communities_v3/mul_units \\
        --out-dir ~/wsp_runs/community_edits/mul
"""

import argparse
import json
import os
import random
import time
from collections import Counter
from typing import Any

import numpy as np

from wsp import model as wsp_model
from wsp.harness.evaluation import collateral
from wsp.synth import data as synth_data
from wsp.harness.interp import attribution, community_map, encoding, neuron_edits, screening


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--communities", nargs="+", required=True, help="output folders of neuron_communities.py")
    parser.add_argument("--out-dir", required=True, help="folder for the screen and the summary (outside the repo)")
    parser.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.5, 1.5, 2.0], help="factors to try")
    parser.add_argument("--max-size", type=int, default=128, help="largest community screened")
    parser.add_argument("--n-top", type=int, default=10, help="candidates taken to the validation half")
    parser.add_argument("--n-random", type=int, default=3, help="layer-matched random sets per candidate")
    parser.add_argument("--batch-size", type=int, default=32, help="sequences per forward pass")
    parser.add_argument(
        "--limit", type=int, default=0, help="screen only the first N candidates (0 = all; for a smoke)"
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Candidates and controls
# ---------------------------------------------------------------------------------------------------------------------


def load_candidates(
    folders: list[str],
    width: int,
    max_size: int,
) -> tuple[list[dict], dict[str, Counter]]:
    """Communities from the runs, deduplicated, with each run's discovery frequency of every neuron.

    Args:
        folders: output folders of neuron_communities.py.
        width: MLP neurons per layer.
        max_size: largest community kept.

    Returns:
        (candidates with `members`, `source` and `always_on_members`; top-k frequency per source).
    """
    candidates: list[dict] = []
    seen: set[tuple[int, ...]] = set()
    frequencies: dict[str, Counter] = {}
    for folder in folders:
        source = os.path.basename(os.path.normpath(folder))
        saved = json.load(open(os.path.join(folder, "communities.json")))
        always_on = {community_map.parse_label(text, width) for text in saved["always_on"]}
        units = np.load(os.path.join(folder, "units.npz"))["discovery_neurons"]
        sets = attribution.neuron_sets([{"neurons": neurons} for neurons in units], width)
        frequencies[source] = Counter(neuron for unit_set in sets for neuron in unit_set)
        for community in saved["all"]:
            members = sorted(community_map.parse_label(text, width) for text in community["neurons"])
            key = tuple(members)
            if not 2 <= len(members) <= max_size or key in seen:
                continue
            seen.add(key)
            candidates.append(
                {
                    "members": members,
                    "source": source,
                    "resolution": community["resolution"],
                    "always_on_members": [neuron for neuron in members if neuron in always_on],
                }
            )
    return candidates, frequencies


def top_attribution(
    community: list[int],
    frequency: Counter,
    width: int,
) -> list[int]:
    """For each layer, as many neurons as the community has there: the most frequent in the top-k outside it."""
    members = set(community)
    chosen = []
    for layer, count in Counter(neuron // width for neuron in community).items():
        pool = [layer * width + index for index in range(width) if layer * width + index not in members]
        pool.sort(key=lambda neuron: -frequency[neuron])
        chosen.extend(pool[:count])
    return chosen


def describe(result: dict[str, Any]) -> str:
    """`exact ±SE pts, gold log-prob (on right / on wrong)`."""
    return (
        f"{result['exact_points'][0]:+.2f}±{result['exact_points'][1]:.2f} pts, gold {result['gold'][0]:+.3f} "
        f"(right {result['gold_on_right'][0]:+.3f} / wrong {result['gold_on_wrong'][0]:+.3f})"
    )


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Screen community edits on the selection half and validate the best on the other half."""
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
    folders = [os.path.expanduser(folder) for folder in args.communities]
    operations = sorted(
        {op for folder in folders for op in json.load(open(os.path.join(folder, "config.json")))["ops"]}
    )

    problems = encoding.encode_all(
        tokenizer, [item for item in synth_data.load("v1", "dev") if item["op"] in operations]
    )
    random.Random(args.seed).shuffle(problems)
    selection, validation = problems[: len(problems) // 2], problems[len(problems) // 2 :]
    candidates, frequencies = load_candidates(folders, width, args.max_size)
    if args.limit:
        candidates = candidates[: args.limit]
    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.batch_size)
    base_selection = screening.score(ablator, selection)
    base_validation = screening.score(ablator, validation)
    report(
        f"problems ({', '.join(operations)}, dev): {len(selection)} selection, {len(validation)} validation; "
        f"base exact "
        f"{100 * base_selection['exact'].mean():.2f}% / {100 * base_validation['exact'].mean():.2f}%, digits right "
        f"{100 * base_selection['right'].mean():.2f}% / {100 * base_validation['right'].mean():.2f}%"
    )
    report(
        f"candidates: {len(candidates)} communities of 2-{args.max_size} neurons from {list(frequencies)}; "
        f"scales {args.scales}"
    )

    # ---- screen on the selection half
    screen = []
    with open(os.path.join(out_dir, "screen.jsonl"), "w") as handle:
        for index, candidate in enumerate(candidates):
            for factor in args.scales:
                result = screening.run_edit(ablator, selection, base_selection, candidate["members"], factor)
                row = {"candidate": index, "factor": factor, "size": len(candidate["members"]), **result}
                screen.append(row)
                handle.write(json.dumps(row) + "\n")
            if index % 50 == 0:
                print(
                    f"  screened {index + 1}/{len(candidates)} candidates ({time.time() - started:.0f} s)", flush=True
                )

    exact_changes = np.array([row["exact_points"][0] for row in screen])
    report(
        f"screen: {len(screen)} edits; exact change on selection: median {np.median(exact_changes):+.2f}, "
        f"share > 0: {(exact_changes > 0).mean():.2f}, best {exact_changes.max():+.2f} pts"
    )
    for factor in args.scales:
        values = np.array([row["exact_points"][0] for row in screen if row["factor"] == factor])
        report(
            f"  scale {factor:g}: median {np.median(values):+.2f}, best {values.max():+.2f}, "
            f"share > 0 {(values > 0).mean():.2f}"
        )

    best_per_candidate: dict[int, dict] = {}
    for row in screen:
        current = best_per_candidate.get(row["candidate"])
        if current is None or row["exact_points"][0] > current["exact_points"][0]:
            best_per_candidate[row["candidate"]] = row
    top = sorted(best_per_candidate.values(), key=lambda row: -row["exact_points"][0])[: args.n_top]

    # ---- validation half with controls
    text_rows = [
        (problem["ids"], list(range(len(problem["ids"]))), None)
        for problem in encoding.text_units(tokenizer, collateral.TEXTS)
    ]
    ablator.set_scaled([], 1.0)
    base_text = ablator.log_probs(text_rows)
    generator = random.Random(args.seed)
    report(
        "validation (best candidates, each at its best selection scale): exact change ±SE in points, gold log-prob "
        "change (on base-right / base-wrong digits); controls scaled alike; text KL = collateral damage"
    )
    validated = []
    for row in top:
        candidate = candidates[row["candidate"]]
        members, factor = candidate["members"], row["factor"]
        frequency = frequencies[candidate["source"]]
        result = screening.run_edit(ablator, validation, base_validation, members, factor)
        random_results = [
            screening.run_edit(
                ablator,
                validation,
                base_validation,
                community_map.layer_matched_random(members, [], width, generator),
                factor,
            )
            for _ in range(args.n_random)
        ]
        matched = community_map.frequency_matched(members, [], frequency, width, generator)
        matched_result = screening.run_edit(ablator, validation, base_validation, matched, factor)
        attribution_result = screening.run_edit(
            ablator, validation, base_validation, top_attribution(members, frequency, width), factor
        )
        kl = screening.text_kl(ablator, text_rows, base_text, {neuron: factor for neuron in members})
        random_exact = statistics_mean([value["exact_points"][0] for value in random_results])
        record = {
            "neurons": [community_map.label(neuron, width) for neuron in members],
            "always_on_members": [community_map.label(neuron, width) for neuron in candidate["always_on_members"]],
            "source": candidate["source"],
            "resolution": candidate["resolution"],
            "factor": factor,
            "selection": row,
            "validation": result,
            "random": random_results,
            "frequency_matched": matched_result,
            "top_attribution": attribution_result,
            "text_kl": kl,
        }
        validated.append(record)
        layers = sorted({neuron // width for neuron in members})
        report(
            f"  {len(members):3d} ({len(candidate['always_on_members'])} always-on) L{layers[0]}-L{layers[-1]} "
            f"{candidate['source']} x{factor:g} | selection {row['exact_points'][0]:+.2f} | "
            f"validation {describe(result)} "
            f"| random {random_exact:+.2f}, matched {matched_result['exact_points'][0]:+.2f}, top-attribution "
            f"{attribution_result['exact_points'][0]:+.2f} pts | text KL {kl:.4f}"
        )
    ablator.close()

    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump(
            {**vars(args), "out_dir": out_dir, "operations": operations, "data": "synth v1 dev"}, handle, indent=1
        )
    with open(os.path.join(out_dir, "validated.json"), "w") as handle:
        json.dump(validated, handle, indent=1)
    with open(os.path.join(out_dir, "candidates.json"), "w") as handle:
        json.dump(
            [
                {
                    **candidate,
                    "members": [community_map.label(neuron, width) for neuron in candidate["members"]],
                    "always_on_members": [
                        community_map.label(neuron, width) for neuron in candidate["always_on_members"]
                    ],
                }
                for candidate in candidates
            ],
            handle,
        )
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"wrote {out_dir}", flush=True)


def statistics_mean(values: list[float]) -> float:
    """Mean, or nan for no values."""
    return sum(values) / len(values) if values else float("nan")


if __name__ == "__main__":
    main()
