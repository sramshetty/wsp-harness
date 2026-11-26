"""Stack community edits: combine the best single edits of `community_edits.py` and see how far they add up.

Offline; no agent; dev only (held-out is not read). Uses the same problems and the same selection / validation halves
as the screen, rebuilt from its config.
  1. Pool: the best `--pool` candidates of the screen (each at its best selection scale), without those whose
     collateral damage on ordinary text (mean next-token KL) exceeds `--max-text-kl`.
  2. Combinations, all chosen on the selection halves only (of `--objective-ops`, pooled; default the screen's own
     operation), optionally rejecting stacks that lower any one operation by more than `--max-op-loss` points:
       - top-k: the k best pieces by their single selection gain, for each k in `--top-k`;
       - greedy: start from nothing and repeatedly add the piece that most raises the selection exact rate; stop when
         nothing raises it or after `--max-steps` pieces.
     A piece that shares a neuron with a different scale already in the combination is skipped.
  3. Every combination is scored on the validation half (teacher-forced exact and gold log-prob) with its text KL,
     against layer-matched random combinations (same neurons per layer and same scales).
  4. Greedy generation (prefill mode, graded as the evaluator does) on the validation half for the base model, the final
     greedy combination, the best top-k and one random control.

Usage:
    uv run --no-sync python scripts/community_stack.py --screen-dir ~/wsp_runs/community_edits/mul \\
        --out-dir ~/wsp_runs/community_stack/mul
"""

import argparse
import json
import os
import random
import time
from typing import Any

import numpy as np

from wsp import model as wsp_model
from wsp.harness.evaluation import collateral
from wsp.harness.interp import community_map, encoding, neuron_edits, screening


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screen-dir", required=True, help="output folder of community_edits.py")
    parser.add_argument("--out-dir", required=True, help="folder for the results (outside the repo)")
    parser.add_argument("--pool", type=int, default=40, help="best single edits to combine")
    parser.add_argument("--max-text-kl", type=float, default=0.05, help="drop pieces with more collateral damage")
    parser.add_argument("--top-k", type=int, nargs="+", default=[2, 3, 5, 10, 20, 40], help="sizes of the top-k stacks")
    parser.add_argument("--max-steps", type=int, default=15, help="most pieces in the greedy stack")
    parser.add_argument("--n-random", type=int, default=3, help="random combinations per combination")
    parser.add_argument("--batch-size", type=int, default=64, help="sequences per forward pass")
    parser.add_argument("--max-new-tokens", type=int, default=12, help="tokens generated per problem")
    parser.add_argument(
        "--objective-ops",
        nargs="+",
        default=None,
        help="operations whose pooled exact rate is maximized (default: the screen's)",
    )
    parser.add_argument(
        "--max-op-loss", type=float, default=None, help="greedy rejects stacks that lower any operation by more (pts)"
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------------------------------
# Combinations
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Build the stacks on the selection halves and score them on the validation halves."""
    args = parse_args()
    screen_dir = os.path.expanduser(args.screen_dir)
    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    lines: list[str] = []

    def report(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    screen_config = json.load(open(os.path.join(screen_dir, "config.json")))
    operations = args.objective_ops or screen_config["operations"]
    if len(screen_config["operations"]) != 1:
        raise ValueError("the screen's halves are rebuilt per operation, which matches a screen of one operation only")
    tokenizer = wsp_model.load_tokenizer()
    model = wsp_model.load_model(dtype="float32")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    width = model.model.layers[0].mlp.down_proj.in_features

    halves = encoding.build_halves(tokenizer, operations, screen_config["seed"])
    selection = {operation: pair[0] for operation, pair in halves.items()}
    validation = {operation: pair[1] for operation, pair in halves.items()}
    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.batch_size)
    base_selection = {operation: screening.score(ablator, items) for operation, items in selection.items()}
    base_validation = {operation: screening.score(ablator, items) for operation, items in validation.items()}
    text_rows = [
        (problem["ids"], list(range(len(problem["ids"]))), None)
        for problem in encoding.text_units(tokenizer, collateral.TEXTS)
    ]
    base_text = ablator.log_probs(text_rows)

    # ---- pool
    candidates = json.load(open(os.path.join(screen_dir, "candidates.json")))
    best: dict[int, dict] = {}
    for line in open(os.path.join(screen_dir, "screen.jsonl")):
        row = json.loads(line)
        if row["candidate"] not in best or row["exact_points"][0] > best[row["candidate"]]["exact_points"][0]:
            best[row["candidate"]] = row
    ranked = sorted(best.values(), key=lambda row: -row["exact_points"][0])
    pool = []
    for row in ranked:
        if len(pool) == args.pool:
            break
        members = [community_map.parse_label(text, width) for text in candidates[row["candidate"]]["members"]]
        piece = {neuron: row["factor"] for neuron in members}
        kl = screening.text_kl(ablator, text_rows, base_text, piece)
        if kl > args.max_text_kl:
            continue
        pool.append({"piece": piece, "selection_single": row["exact_points"][0], "text_kl": kl, "row": row})
    report(
        f"pool: {len(pool)} pieces (best single edits of the {screen_config['operations']} screen, text KL <= "
        f"{args.max_text_kl:g}); single selection gains {pool[0]['selection_single']:+.2f} to "
        f"{pool[-1]['selection_single']:+.2f} pts"
    )
    loss_text = "none" if args.max_op_loss is None else f"{args.max_op_loss:g} pts"
    report(
        f"objective: exact change pooled over the selection halves of {operations}; most any operation may lose: "
        f"{loss_text}"
    )
    report(
        "base exact (teacher-forced), selection / validation: "
        + ", ".join(
            f"{operation} {100 * base_selection[operation]['exact'].mean():.2f}% / "
            f"{100 * base_validation[operation]['exact'].mean():.2f}%"
            for operation in operations
        )
    )

    def acceptable(result: dict[str, dict[str, Any]]) -> bool:
        if args.max_op_loss is None:
            return True
        return all(result[operation]["exact_points"][0] >= -args.max_op_loss for operation in operations)

    # ---- top-k stacks (by the single gains of the screen)
    stacks: list[dict] = []
    for size in args.top_k:
        combination: dict[int, float] = {}
        used = 0
        for entry in pool[:size]:
            merged = screening.merge(combination, entry["piece"])
            if merged is not None:
                combination, used = merged, used + 1
        stacks.append({"name": f"top-{size}", "pieces": used, "combination": combination})

    # ---- greedy stack on the selection halves
    combination = {}
    current = 0.0
    remaining = list(range(len(pool)))
    greedy_path = []
    for step in range(args.max_steps):
        best_step = None
        for index in remaining:
            merged = screening.merge(combination, pool[index]["piece"])
            if merged is None:
                continue
            result = screening.evaluate_operations(ablator, selection, base_selection, merged)
            gain = result["all"]["exact_points"][0]
            if acceptable(result) and (best_step is None or gain > best_step[0]):
                best_step = (gain, index, merged)
        if best_step is None or best_step[0] <= current:
            break
        current, chosen, combination = best_step
        remaining.remove(chosen)
        greedy_path.append(chosen)
        stacks.append({"name": f"greedy-{step + 1}", "pieces": step + 1, "combination": dict(combination)})
        print(f"  greedy step {step + 1}: selection {current:+.2f} pts ({time.time() - started:.0f} s)", flush=True)

    # ---- validation of every stack, with random controls
    generator = random.Random(1)
    report(
        "stack | pieces | neurons | selection exact (all) | validation exact ±SE: all; "
        + "; ".join(operations)
        + " | random combinations on validation (all) | text KL"
    )
    for stack in stacks:
        combination = stack["combination"]
        stack["selection"] = screening.evaluate_operations(ablator, selection, base_selection, combination)
        stack["validation"] = screening.evaluate_operations(ablator, validation, base_validation, combination)
        stack["random"] = [
            screening.evaluate_operations(
                ablator, validation, base_validation, screening.random_like(combination, width, generator)
            )
            for _ in range(args.n_random)
        ]
        stack["text_kl"] = screening.text_kl(ablator, text_rows, base_text, combination)
        random_exact = [result["all"]["exact_points"][0] for result in stack["random"]]
        per_operation = "; ".join(
            f"{stack['validation'][operation]['exact_points'][0]:+.2f}±{stack['validation'][operation]['exact_points'][1]:.2f}"
            for operation in operations
        )
        report(
            f"  {stack['name']:10s} | {stack['pieces']:2d} | {len(combination):4d} | "
            f"{stack['selection']['all']['exact_points'][0]:+.2f} | "
            f"{stack['validation']['all']['exact_points'][0]:+.2f}±"
            f"{stack['validation']['all']['exact_points'][1]:.2f}; "
            f"{per_operation} | {np.mean(random_exact):+.2f} [{min(random_exact):+.2f}, {max(random_exact):+.2f}] | "
            f"{stack['text_kl']:.4f}"
        )

    # ---- generation on the validation halves
    greedy_stacks = [stack for stack in stacks if stack["name"].startswith("greedy")]
    top_stacks = [stack for stack in stacks if stack["name"].startswith("top")]
    chosen_stacks = ([greedy_stacks[-1]] if greedy_stacks else []) + [
        max(top_stacks, key=lambda stack: stack["selection"]["all"]["exact_points"][0])
    ]
    validation_items = {operation: [problem["item"] for problem in validation[operation]] for operation in operations}

    def generate(factors: dict[int, float]) -> dict[str, np.ndarray]:
        return {
            operation: screening.generation_exact(
                model, tokenizer, ablator, items, factors, args.batch_size, args.max_new_tokens
            )
            for operation, items in validation_items.items()
        }

    base_generation = generate({})
    report(
        "generation (greedy, prefill, strict), validation base: "
        + ", ".join(f"{operation} {100 * values.mean():.2f}%" for operation, values in base_generation.items())
    )
    for stack in chosen_stacks:
        for label_text, combination in (
            (stack["name"], stack["combination"]),
            (f"{stack['name']} random", screening.random_like(stack["combination"], width, generator)),
        ):
            edited = generate(combination)
            changes = {
                operation: screening.paired(100 * (edited[operation] - base_generation[operation]))
                for operation in operations
            }
            changes["all"] = screening.paired(
                100
                * (
                    np.concatenate([edited[operation] for operation in operations])
                    - np.concatenate([base_generation[operation] for operation in operations])
                )
            )
            stack.setdefault("generation", {})[label_text] = changes
            report(
                f"  {label_text:18s}: all {changes['all'][0]:+.2f}±{changes['all'][1]:.2f}; "
                + "; ".join(
                    f"{operation} {changes[operation][0]:+.2f}±{changes[operation][1]:.2f}" for operation in operations
                )
            )
    ablator.close()

    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump({**vars(args), "screen": screen_config, "data": "synth v1 dev"}, handle, indent=1)
    with open(os.path.join(out_dir, "stacks.json"), "w") as handle:
        json.dump(
            [
                {
                    **{key: value for key, value in stack.items() if key != "combination"},
                    "combination": {
                        community_map.label(neuron, width): factor for neuron, factor in stack["combination"].items()
                    },
                }
                for stack in stacks
            ]
            + [{"greedy_path": greedy_path, "pool": [{**entry, "piece": len(entry["piece"])} for entry in pool]}],
            handle,
            indent=1,
        )
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
