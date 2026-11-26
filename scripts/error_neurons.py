"""Interpretability candidates for fine-grained edits: error-associated neurons and the feeders of a community stack.

Offline; dev selection halves only (the same per-operation halves as `community_stack.py`); no weight is changed.
  1. Error contrast. Units are answer digits (teacher-forced); a unit is wrong when the gold digit is not the top
     prediction. Within each stratum (cell x digit place) with enough right and wrong units, each MLP neuron's
     activation (the input of `down_proj`) at the digit position is compared between wrong and right units: the
     standardized mean difference, averaged over strata weighted by their harmonic size. A null comes from shuffling the
     right / wrong labels within strata (`--permutations`); neurons beyond the null's largest |effect| are kept.
     Positive = more active when the model is wrong (a candidate to weaken); negative = less active (missing input).
  2. Feeders. For a community stack, the community's first-order contribution to the gold log-prob on the wrong units,
     T = sum over its members of activation x dJ/d(activation), is attributed to every other MLP neuron
     (|activation x dT/d(activation)|, summed over wrong units); the top `--n-feeders` are its feeders.
Writes `neurons.json` (lists of flat neuron labels) and `summary.txt`.

Usage:
    uv run --no-sync python scripts/error_neurons.py --stack-dir ~/wsp_runs/community_stack/all_ops \\
        --out-dir ~/wsp_runs/error_neurons/v1
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

from wsp import model as wsp_model
from wsp.harness.interp import attribution, community_map, encoding


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stack-dir", required=True, help="output folder of community_stack.py")
    parser.add_argument("--stack", default="greedy-9", help="the stack whose feeders are found")
    parser.add_argument("--out-dir", required=True, help="folder for the results (outside the repo)")
    parser.add_argument("--ops", nargs="+", default=["add", "sub", "mul"])
    parser.add_argument("--seed", type=int, default=0, help="seed of the selection / validation halves")
    parser.add_argument("--min-per-group", type=int, default=5, help="right and wrong units a stratum needs")
    parser.add_argument(
        "--strata",
        choices=("cell", "digit"),
        default="digit",
        help="match wrong and right units on cell x place, or also on the gold digit and the operands' digits there",
    )
    parser.add_argument("--permutations", type=int, default=20, help="label shuffles for the null")
    parser.add_argument("--n-feeders", type=int, default=200, help="feeders kept")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Feeders
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Find error-associated neurons and the feeders of a community stack."""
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
    halves = encoding.build_halves(tokenizer, args.ops, args.seed)
    problems = [problem for operation in args.ops for problem in halves[operation][0]]

    # ---- error contrast
    activations, right, owner = attribution.digit_activations(model, tokenizer.pad_token_id, problems, args.batch_size)
    places = []
    for problem in problems:
        count = len(problem["positions"])
        places.extend(range(count - 1, -1, -1))

    def stratum(index: int, place: int) -> str:
        item = problems[index]["item"]
        key = f"{item['cell']}|p{place}"
        if args.strata == "digit":
            # the gold digit and the operands' digits at that place: wrong and right units then see the same tokens
            operand_digits = [
                str(item[name])[::-1][place] if place < len(str(item[name])) else "-" for name in ("a", "b")
            ]
            key += f"|g{item['answer'][::-1][place]}|{''.join(operand_digits)}"
        return key

    strata = [stratum(index, place) for index, place in zip(owner, places, strict=True)]
    effect, used = attribution.contrast(activations, right, strata, args.min_per_group)
    generator = np.random.default_rng(args.seed)
    null_max = []
    for _ in range(args.permutations):
        shuffled = right.copy()
        by_stratum: dict[str, list[int]] = defaultdict(list)
        for index, stratum in enumerate(strata):
            by_stratum[stratum].append(index)
        for members in by_stratum.values():
            shuffled[members] = generator.permutation(shuffled[members])
        null_effect, _ = attribution.contrast(activations, shuffled, strata, args.min_per_group)
        null_max.append(np.abs(null_effect).max())
    threshold = float(np.max(null_max))
    over = np.argsort(-effect)
    under = np.argsort(effect)
    error_up = [int(neuron) for neuron in over if effect[neuron] > threshold]
    error_down = [int(neuron) for neuron in under if effect[neuron] < -threshold]
    report(
        f"units: {len(right)} digits ({(~right).sum()} wrong) from {len(problems)} selection problems of {args.ops}; "
        f"{used} strata (cell x place) with >= {args.min_per_group} right and wrong"
    )
    report(
        f"contrast: null max |effect| over {args.permutations} shuffles {threshold:.3f}; more active when wrong: "
        f"{len(error_up)} neurons (top {effect[over[0]]:.3f}); less active when wrong: {len(error_down)} (top "
        f"{effect[under[0]]:.3f})"
    )
    report(f"  top up: {[(community_map.label(n, width), round(float(effect[n]), 3)) for n in error_up[:12]]}")
    report(f"  top down: {[(community_map.label(n, width), round(float(effect[n]), 3)) for n in error_down[:12]]}")

    saved = json.load(open(os.path.join(os.path.expanduser(args.stack_dir), "stacks.json")))
    stack = next(entry for entry in saved if entry.get("name") == args.stack)
    members = sorted(community_map.parse_label(text, width) for text in stack["combination"])
    member_effect = {community_map.label(n, width): round(float(effect[n]), 3) for n in members}
    report(f"  {args.stack} members' contrast effect: {member_effect}")
    report(
        f"  overlap with {args.stack}: up {len(set(error_up) & set(members))}, "
        f"down {len(set(error_down) & set(members))}"
    )
    layer_counts = np.bincount(np.array(error_up + error_down, dtype=int) // width, minlength=len(model.model.layers))
    report(f"  significant neurons per layer: {layer_counts.tolist()}")

    # ---- feeders of the stack on the wrong units
    wrong_units = set()
    cursor = 0
    for index, problem in enumerate(problems):
        for digit in range(len(problem["positions"])):
            if not right[cursor]:
                wrong_units.add((index, digit))
            cursor += 1
    model.set_attn_implementation("eager")  # the fused attention kernel has no second-order gradient
    feeder_scores = attribution.feeders(
        model, tokenizer.pad_token_id, problems, wrong_units, members, width, args.batch_size
    )
    top_feeders = [int(neuron) for neuron in np.argsort(-feeder_scores)[: args.n_feeders]]
    share = feeder_scores[top_feeders].sum() / max(feeder_scores.sum(), 1e-12)
    report(
        f"feeders of {args.stack}: top {args.n_feeders} hold {share:.2f} of the total; per layer "
        f"{np.bincount(np.array(top_feeders) // width, minlength=len(model.model.layers)).tolist()}; overlap with "
        f"error neurons {len(set(top_feeders) & set(error_up + error_down))}"
    )
    report(f"  top: {[community_map.label(n, width) for n in top_feeders[:15]]}")
    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "neurons.json"), "w") as handle:
        json.dump(
            {
                "error_up": [community_map.label(n, width) for n in error_up],
                "error_down": [community_map.label(n, width) for n in error_down],
                "effect_threshold": threshold,
                "feeders": [community_map.label(n, width) for n in top_feeders],
                "stack_members": [community_map.label(n, width) for n in members],
            },
            handle,
            indent=1,
        )
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump({**vars(args), "data": "synth v1 dev, selection halves"}, handle, indent=1)
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
