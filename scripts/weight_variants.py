"""Edit variants at the places a weight-deletion edit found: other scale factors than zero, and a low-rank write edit.

Offline; dev only. The same per-operation selection / validation halves as `community_stack.py`.
  1. Scales: the entries of two deletion sets (`--writes-set`, `--reads-set`, from `weight_deletions.py`) are multiplied
     by factors from a grid (1 = unchanged, 0 = deleted, negative = sign flipped); every pair is scored on the selection
     halves.
  2. Low-rank write: the `down_proj` columns of the writes set's neurons get `alpha * |column| * u_layer`, where u is
     the mean over the wrong selection digits of (unembedding of the gold digit - unembedding of the predicted token),
     taken back through the final norm and the layer's post-MLP norm (times their scales; no gradient); the same edit
     on random neurons of the same layers is the control.
  The best acceptable setting of each family (pooled selection exact; no operation below -`--max-op-loss`) is scored on
  the validation halves (teacher-forced and greedy generation).

Usage:
    uv run --no-sync python scripts/weight_variants.py --results ~/wsp_runs/weight_deletions/v2/results.json \\
        --out-dir ~/wsp_runs/weight_variants/v1
"""

import argparse
import json
import os
import random
import time
from typing import Any

import numpy as np
import torch

from wsp import model as wsp_model
from wsp.harness.interp import attribution, encoding, neuron_edits, screening


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="results.json of weight_deletions.py")
    parser.add_argument("--writes-set", default="community/writes/first/128")
    parser.add_argument("--reads-set", default="global/reads/measured/4")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ops", nargs="+", default=["add", "sub", "mul"])
    parser.add_argument("--seed", type=int, default=0, help="seed of the halves (and of the random control)")
    parser.add_argument("--write-factors", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.0, -0.25, -0.5])
    parser.add_argument("--read-factors", type=float, nargs="+", default=[1.0, 0.5, 0.0, -0.5])
    parser.add_argument("--alphas", type=float, nargs="+", default=[-0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--max-op-loss", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    """Score the scale grid and the low-rank write edit; validate the best of each."""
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
    rows = {
        f"{row['arm']}/{row['kind']}/{row['mode']}/{row['k']}": row["deleted"]
        for row in json.load(open(os.path.expanduser(args.results)))
    }

    def entries_of(name: str) -> dict[str, list[int]]:
        grouped: dict[str, list[int]] = {}
        for tensor, position in rows[name]:
            grouped.setdefault(tensor, []).append(int(position))
        return grouped

    writes, reads = entries_of(args.writes_set), entries_of(args.reads_set)
    write_neurons = sorted(
        {
            int(tensor.split(".")[0].lstrip("L")) * width + position % width
            for tensor, positions in writes.items()
            for position in positions
        }
    )
    halves = encoding.build_halves(tokenizer, args.ops, args.seed)
    selection = {operation: pair[0] for operation, pair in halves.items()}
    validation = {operation: pair[1] for operation, pair in halves.items()}
    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.batch_size)
    base_selection = {operation: screening.score(ablator, items) for operation, items in selection.items()}
    base_validation = {operation: screening.score(ablator, items) for operation, items in validation.items()}
    validation_items = {operation: [problem["item"] for problem in validation[operation]] for operation in args.ops}

    def generate() -> dict[str, np.ndarray]:
        return {
            operation: screening.generation_exact(
                model, tokenizer, ablator, items, {}, args.batch_size, args.max_new_tokens
            )
            for operation, items in validation_items.items()
        }

    base_generation = generate()
    change = neuron_edits.Change(model)
    families: dict[str, list[dict]] = {"scales": [], "low-rank": [], "low-rank random": []}
    report(f"writes set {args.writes_set} ({len(write_neurons)} neurons), reads set {args.reads_set}")

    def score(family: str, setting: dict[str, Any]) -> None:
        result = screening.evaluate_operations(ablator, selection, base_selection, {})
        acceptable = all(result[op]["exact_points"][0] >= -args.max_op_loss for op in args.ops)
        families[family].append({"setting": setting, "selection": result, "acceptable": acceptable})
        report(
            f"  {family:15s} {setting} | selection {result['all']['exact_points'][0]:+.2f}; "
            + "; ".join(f"{op} {result[op]['exact_points'][0]:+.2f}" for op in args.ops)
            + ("" if acceptable else " (rejected)")
        )

    # ---- scales at the same entries
    for write_factor in args.write_factors:
        for read_factor in args.read_factors:
            if write_factor == 1.0 and read_factor == 1.0:
                continue
            change.scale_entries(writes, write_factor)
            change.scale_entries(reads, read_factor)
            score("scales", {"writes": write_factor, "reads": read_factor})
            change.restore()

    # ---- low-rank write along the error direction
    direction = attribution.error_direction(model, ablator, selection)
    final_scale = 1.0 + model.model.norm.weight.float()
    layers = sorted({neuron // width for neuron in write_neurons})
    directions = {}
    for layer in layers:
        post_scale = 1.0 + model.model.layers[layer].post_feedforward_layernorm.weight.float()
        # the norms' Jacobians (ignoring the RMS coupling) carry a residual direction back to the MLP's output space by
        # multiplying with their scales; dividing would blow up where a scale is near zero
        vector = direction * final_scale * post_scale
        if not torch.isfinite(vector).all() or vector.norm() == 0:
            raise ValueError(f"no usable write direction at layer {layer}")
        directions[layer] = vector / vector.norm()
    generator = random.Random(args.seed)
    random_neurons = []
    for neuron in write_neurons:
        layer = neuron // width
        while True:
            candidate = layer * width + generator.randrange(width)
            if candidate not in write_neurons and candidate not in random_neurons:
                random_neurons.append(candidate)
                break
    for alpha in args.alphas:
        for family, neurons in (("low-rank", write_neurons), ("low-rank random", random_neurons)):
            change.add_to_columns(neurons, directions, alpha, width)
            score(family, {"alpha": alpha})
            change.restore()

    # ---- validation of each family's best acceptable setting
    report("validation (each family at its best acceptable selection setting): teacher-forced, then generation")
    for family, scored in families.items():
        options = [entry for entry in scored if entry["acceptable"]]
        if not options:
            report(f"  {family}: no acceptable setting")
            continue
        best = max(options, key=lambda entry: entry["selection"]["all"]["exact_points"][0])
        setting = best["setting"]
        if family == "scales":
            change.scale_entries(writes, setting["writes"])
            change.scale_entries(reads, setting["reads"])
        else:
            change.add_to_columns(
                write_neurons if family == "low-rank" else random_neurons, directions, setting["alpha"], width
            )
        teacher_forced = screening.evaluate_operations(ablator, validation, base_validation, {})
        generated = generate()
        change.restore()
        changes = {op: screening.paired(100 * (generated[op] - base_generation[op])) for op in args.ops}
        changes["all"] = screening.pooled_change(generated, base_generation, args.ops)
        best["validation"], best["generation"] = teacher_forced, changes
        report(
            f"  {family:15s} {setting} | selection {best['selection']['all']['exact_points'][0]:+.2f} | validation TF "
            f"{teacher_forced['all']['exact_points'][0]:+.2f} | "
            f"generation {changes['all'][0]:+.2f}±{changes['all'][1]:.2f}; "
            + "; ".join(f"{op} {changes[op][0]:+.2f}" for op in args.ops)
        )
    ablator.close()
    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump({**vars(args), "data": "synth v1 dev"}, handle, indent=1)
    with open(os.path.join(out_dir, "results.json"), "w") as handle:
        json.dump(families, handle, indent=1)
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
