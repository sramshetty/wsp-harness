"""Combine weight-deletion sets found by `weight_deletions.py` (and optionally a community stack's neuron scalings) and
score each combination on the selection and validation halves.

Offline; dev only. A set is named `arm/kind/mode/k` after a row of a `results.json`; a combination is a `+`-joined list
of set names, optionally with `stack:<name>` for a community stack's scalings. Combinations are compared on the
selection halves (the choice) and reported on the validation halves (teacher-forced and greedy generation).

Usage:
    uv run --no-sync python scripts/deletion_combine.py --results ~/wsp_runs/weight_deletions/v2/results.json \\
        --stack-dir ~/wsp_runs/community_stack/all_ops \\
        --combination community/writes/first/128 --combination community/writes/first/128+global/reads/measured/4 \\
        --out-dir ~/wsp_runs/deletion_combine/v1
"""

import argparse
import json
import os
import time
from typing import Any

import numpy as np
import torch

from wsp import model as wsp_model
from wsp.harness.interp import encoding, neuron_edits, screening


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="results.json of weight_deletions.py")
    parser.add_argument("--stack-dir", required=True, help="output folder of community_stack.py")
    parser.add_argument("--combination", action="append", required=True, help="`+`-joined set names")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ops", nargs="+", default=["add", "sub", "mul"])
    parser.add_argument("--seed", type=int, default=0, help="seed of the selection / validation halves")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    """Score every combination."""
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
    rows = json.load(open(os.path.expanduser(args.results)))
    sets = {f"{row['arm']}/{row['kind']}/{row['mode']}/{row['k']}": row["deleted"] for row in rows}
    saved = json.load(open(os.path.join(os.path.expanduser(args.stack_dir), "stacks.json")))
    halves = encoding.build_halves(tokenizer, args.ops, args.seed)
    selection = {operation: pair[0] for operation, pair in halves.items()}
    validation = {operation: pair[1] for operation, pair in halves.items()}
    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.eval_batch_size)
    validation_items = {operation: [problem["item"] for problem in validation[operation]] for operation in args.ops}

    def generate() -> dict[str, np.ndarray]:
        return {
            operation: screening.generation_exact(
                model, tokenizer, ablator, items, {}, args.eval_batch_size, args.max_new_tokens
            )
            for operation, items in validation_items.items()
        }

    base_selection = {operation: screening.score(ablator, items) for operation, items in selection.items()}
    base_validation = {operation: screening.score(ablator, items) for operation, items in validation.items()}
    base_generation = generate()
    results: list[dict[str, Any]] = []
    report(
        "combination | weights deleted | neurons scaled | selection exact all | validation TF | generation ±SE; per op"
    )
    for combination in args.combination:
        saved_columns: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        deleted: set[tuple[str, int]] = set()
        scaled = 0
        with torch.no_grad():
            for part in combination.split("+"):
                if part.startswith("stack:"):
                    stack = next(entry for entry in saved if entry.get("name") == part.split(":", 1)[1])
                    for text, factor in stack["combination"].items():
                        layer, neuron = (int(value) for value in text.lstrip("L").split("."))
                        weight = model.model.layers[layer].mlp.down_proj.weight
                        saved_columns.append((weight, weight[:, neuron].clone(), neuron))
                        weight[:, neuron] *= factor
                        scaled += 1
                    continue
                deleted.update((tensor, position) for tensor, position in sets[part])
            by_tensor: dict[str, list[int]] = {}
            for tensor, position in deleted:
                by_tensor.setdefault(tensor, []).append(position)
            flat_saved: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            for tensor, positions in by_tensor.items():
                layer_text, name = tensor.split(".")
                weight = getattr(model.model.layers[int(layer_text.lstrip("L"))].mlp, name).weight.view(-1)
                index = torch.tensor(positions, device=weight.device)
                flat_saved.append((weight, index, weight[index].clone()))
                weight[index] = 0
        selection_result = screening.evaluate_operations(ablator, selection, base_selection, {})
        validation_result = screening.evaluate_operations(ablator, validation, base_validation, {})
        generated = generate()
        with torch.no_grad():
            for flat_weight, index, values in reversed(flat_saved):
                flat_weight[index] = values
            for weight, column, neuron in reversed(saved_columns):
                weight[:, neuron] = column
        changes = {op: screening.paired(100 * (generated[op] - base_generation[op])) for op in args.ops}
        changes["all"] = screening.pooled_change(generated, base_generation, args.ops)
        results.append(
            {
                "combination": combination,
                "deleted": len(deleted),
                "scaled": scaled,
                "selection": selection_result,
                "validation": validation_result,
                "generation": changes,
            }
        )
        report(
            f"  {combination} | {len(deleted)} | {scaled} | {selection_result['all']['exact_points'][0]:+.2f} | "
            f"{validation_result['all']['exact_points'][0]:+.2f} | {changes['all'][0]:+.2f}±{changes['all'][1]:.2f}; "
            + "; ".join(f"{op} {changes[op][0]:+.2f}" for op in args.ops)
        )
    ablator.close()
    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump({**vars(args), "data": "synth v1 dev"}, handle, indent=1)
    with open(os.path.join(out_dir, "results.json"), "w") as handle:
        json.dump(results, handle, indent=1)
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
