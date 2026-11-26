"""Check a stacked community edit on other dev operations: does a gain on one operation cost the others?

Offline; dev only. Greedy prefill-mode generation, graded strictly as the evaluator grades, for the base model, the
stack and layer-matched random stacks (same neurons per layer and scales), per operation, paired per item.

Usage:
    uv run --no-sync python scripts/community_check.py --stacks ~/wsp_runs/community_stack/mul/stacks.json \\
        --stack greedy-7 --out-dir ~/wsp_runs/community_check/mul_greedy7
"""

import argparse
import json
import os
import random
import time

import numpy as np

from wsp import model as wsp_model
from wsp.synth import data as synth_data
from wsp.harness.interp import community_map, neuron_edits, screening


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stacks", required=True, help="stacks.json of community_stack.py")
    parser.add_argument("--stack", required=True, help="name of the stack to check (e.g. greedy-7)")
    parser.add_argument("--out-dir", required=True, help="folder for the results (outside the repo)")
    parser.add_argument("--ops", nargs="+", default=["add", "sub", "mul"], help="dev operations to score")
    parser.add_argument("--n-random", type=int, default=2, help="random stacks")
    parser.add_argument("--batch-size", type=int, default=64, help="sequences per generation batch")
    parser.add_argument("--max-new-tokens", type=int, default=12, help="tokens generated per problem")
    parser.add_argument("--seed", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """Score the stack and its random controls on each dev operation."""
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
    saved = json.load(open(os.path.expanduser(args.stacks)))
    stack = next(entry for entry in saved if entry.get("name") == args.stack)
    combination = {community_map.parse_label(text, width): factor for text, factor in stack["combination"].items()}
    generator = random.Random(args.seed)
    controls = [screening.random_like(combination, width, generator) for _ in range(args.n_random)]
    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.batch_size)
    report(f"stack {args.stack}: {len(combination)} neurons; factors {sorted(set(combination.values()))}")
    report("dev operation | items | base exact | stack change ±SE (pts) | random stacks change (pts)")

    results = {}
    for operation in args.ops:
        items = [item for item in synth_data.load("v1", "dev") if item["op"] == operation]

        def exact(factors: dict[int, float], chosen: list[dict] = items) -> np.ndarray:
            return screening.generation_exact(
                model, tokenizer, ablator, chosen, factors, args.batch_size, args.max_new_tokens
            )

        base = exact({})
        edited = exact(combination)
        change = screening.paired(100 * (edited - base))
        random_changes = [screening.paired(100 * (exact(control) - base)) for control in controls]
        results[operation] = {
            "items": len(items),
            "base_exact": float(base.mean()),
            "stack_exact": float(edited.mean()),
            "change_points": change,
            "random_change_points": random_changes,
        }
        report(
            f"  {operation} | {len(items)} | {100 * base.mean():.2f}% | {change[0]:+.2f}±{change[1]:.2f} | "
            + ", ".join(f"{value[0]:+.2f}±{value[1]:.2f}" for value in random_changes)
        )
    ablator.close()
    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "check.json"), "w") as handle:
        json.dump({"config": vars(args), "results": results}, handle, indent=1)
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
