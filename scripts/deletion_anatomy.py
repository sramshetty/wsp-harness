"""Anatomy of a weight-deletion edit: where its gain comes from, and what the residual dimensions it reads carry.

Offline; dev validation halves only (the same per-operation halves as `community_stack.py`); no weight is kept edited.
  1. Breakdown: greedy generation on the validation halves for the unedited model and for each named edit (a `+`-joined
     list of deletion sets of `weight_deletions.py`); exact-rate change per operation, per carry / borrow bin and per
     cell, with paired standard errors.
  2. Dimensions: for each residual dimension read by a deleted gate / up weight (e.g. 97), at the digit positions of the
     validation problems: its size against the other dimensions (raw residual before the MLP's norm, and the MLP's
     normalized input), how it varies with the operation, the borrow / carry arriving at the digit and the gold digit
     (share of variance explained), and which digit tokens the dimension favours at the output (logit lens of the unit
     vector through the final norm and the tied unembedding).

Usage:
    uv run --no-sync python scripts/deletion_anatomy.py --results ~/wsp_runs/weight_deletions/v2/results.json \\
        --edit community/writes/first/128+global/reads/measured/4 --edit community/writes/first/128 \\
        --edit global/reads/measured/4 --out-dir ~/wsp_runs/deletion_anatomy/v1
"""

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from wsp import model as wsp_model
from wsp.synth import score as synth_score
from wsp.harness.interp import encoding, neuron_edits, screening

DIGITS = "0123456789"


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, help="results.json of weight_deletions.py")
    parser.add_argument("--edit", action="append", required=True, help="`+`-joined deletion set names")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--ops", nargs="+", default=["add", "sub", "mul"])
    parser.add_argument("--seed", type=int, default=0, help="seed of the selection / validation halves")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--min-cell", type=int, default=15, help="smallest cell reported")
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------------------------------
# Edits
# ---------------------------------------------------------------------------------------------------------------------


def deletion_entries(rows: dict[str, list], names: str) -> dict[str, list[int]]:
    """The union of named deletion sets as {"L<layer>.<projection>": flat positions}."""
    entries: dict[str, set[int]] = defaultdict(set)
    for name in names.split("+"):
        for tensor, position in rows[name]:
            entries[tensor].add(int(position))
    return {tensor: sorted(positions) for tensor, positions in entries.items()}


class Applied:
    """Zeroes the entries of an edit for the duration of a `with` block."""

    def __init__(self, model: Any, entries: dict[str, list[int]]) -> None:
        self.model = model
        self.entries = entries
        self.saved: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def __enter__(self) -> "Applied":
        with torch.no_grad():
            for tensor, positions in self.entries.items():
                layer_text, name = tensor.split(".")
                weight = getattr(self.model.model.layers[int(layer_text.lstrip("L"))].mlp, name).weight.view(-1)
                index = torch.tensor(positions, device=weight.device)
                self.saved.append((weight, index, weight[index].clone()))
                weight[index] = 0
        return self

    def __exit__(self, *_: Any) -> None:
        with torch.no_grad():
            for weight, index, values in reversed(self.saved):
                weight[index] = values


def read_dimensions(entries: dict[str, list[int]], hidden: int) -> list[tuple[int, str, int, int]]:
    """(layer, projection, neuron, input dimension) of every deleted gate / up weight ([neurons, hidden] tensors)."""
    reads = []
    for tensor, positions in entries.items():
        layer_text, name = tensor.split(".")
        if name in ("gate_proj", "up_proj"):
            reads.extend(
                (int(layer_text.lstrip("L")), name, position // hidden, position % hidden) for position in positions
            )
    return reads


# ---------------------------------------------------------------------------------------------------------------------
# Breakdown
# ---------------------------------------------------------------------------------------------------------------------


def grouped(
    items: list[dict],
    base: np.ndarray,
    edited: np.ndarray,
    key: Any,
    min_size: int,
) -> list[tuple[str, int, float, float, float]]:
    """(group, items, base exact %, change points, SE) per group with at least `min_size` items, by change."""
    groups: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        groups[key(item)].append(index)
    rows = []
    for name, members in groups.items():
        if len(members) < min_size:
            continue
        change = screening.paired(100 * (edited[members] - base[members]))
        rows.append((name, len(members), 100 * float(base[members].mean()), change[0], change[1]))
    return sorted(rows, key=lambda row: -row[3])


# ---------------------------------------------------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def residual_at_digits(
    model: Any,
    pad_id: int,
    problems: list[dict],
    layers: list[int],
    batch_size: int,
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Per layer, (raw residual before the MLP's norm, the MLP's normalized input) at each digit position."""
    device = next(model.parameters()).device
    captured: dict[tuple[int, str], torch.Tensor] = {}

    def keep(layer: int, which: str) -> Any:
        def hook(_module: Any, inputs: tuple) -> None:
            captured[(layer, which)] = inputs[0]

        return hook

    handles = []
    for layer in layers:
        block = model.model.layers[layer]
        handles.append(block.pre_feedforward_layernorm.register_forward_pre_hook(keep(layer, "raw")))
        handles.append(block.mlp.register_forward_pre_hook(keep(layer, "normalized")))
    collected: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    try:
        for start in range(0, len(problems), batch_size):
            batch = problems[start : start + batch_size]
            length = max(len(problem["ids"]) for problem in batch)
            input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), length), dtype=torch.long, device=device)
            for row, problem in enumerate(batch):
                input_ids[row, : len(problem["ids"])] = torch.tensor(problem["ids"], device=device)
                mask[row, : len(problem["ids"])] = 1
            model.model(input_ids=input_ids, attention_mask=mask)
            for key, value in captured.items():
                for row, problem in enumerate(batch):
                    collected[key].append(value[row, problem["positions"]].float().cpu().numpy())
    finally:
        for handle in handles:
            handle.remove()
    return {
        layer: (np.concatenate(collected[(layer, "raw")]), np.concatenate(collected[(layer, "normalized")]))
        for layer in layers
    }


def explained(values: np.ndarray, labels: list[Any]) -> float:
    """Share of the variance of `values` explained by the group means of `labels` (eta squared)."""
    groups: dict[Any, list[float]] = defaultdict(list)
    for value, label in zip(values, labels, strict=True):
        groups[label].append(value)
    mean = values.mean()
    between = sum(len(group) * (np.mean(group) - mean) ** 2 for group in groups.values())
    total = ((values - mean) ** 2).sum()
    return float(between / total) if total > 0 else float("nan")


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Break the edits' gains down and describe the dimensions they read."""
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
    hidden = model.config.hidden_size
    results = json.load(open(os.path.expanduser(args.results)))
    rows = {f"{row['arm']}/{row['kind']}/{row['mode']}/{row['k']}": row["deleted"] for row in results}
    halves = encoding.build_halves(tokenizer, args.ops, args.seed)
    problems = [problem for operation in args.ops for problem in halves[operation][1]]
    items = [problem["item"] for problem in problems]
    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.batch_size)

    def generate() -> np.ndarray:
        return screening.generation_exact(model, tokenizer, ablator, items, {}, args.batch_size, args.max_new_tokens)

    # ---- breakdown
    base = generate()
    report(f"validation halves of {args.ops}: {len(items)} problems, base exact {100 * base.mean():.2f}%")
    record: dict[str, Any] = {"edits": {}}
    for name in args.edit:
        entries = deletion_entries(rows, name)
        with Applied(model, entries):
            edited = generate()
        change = screening.paired(100 * (edited - base))
        report(f"edit {name}: {sum(len(p) for p in entries.values())} weights, {change[0]:+.2f}±{change[1]:.2f} pts")
        by_op = grouped(items, base, edited, lambda item: item["op"], 1)
        by_carry = grouped(items, base, edited, lambda item: f"{item['op']}|c{item['carry_bin']}", args.min_cell)
        by_cell = grouped(items, base, edited, lambda item: item["cell"], args.min_cell)
        by_format = grouped(items, base, edited, lambda item: f"{item['op']}|{item['format']}", args.min_cell)
        for title, table in (("operation", by_op), ("operation x carry/borrow bin", by_carry), ("format", by_format)):
            report(
                f"  by {title}: " + "; ".join(f"{g} ({n}, base {b:.0f}%) {c:+.1f}±{s:.1f}" for g, n, b, c, s in table)
            )
        report(
            "  cells, largest gains: "
            + "; ".join(f"{g} ({n}, base {b:.0f}%) {c:+.1f}" for g, n, b, c, _ in by_cell[:8])
        )
        report(
            "  cells, largest losses: "
            + "; ".join(f"{g} ({n}, base {b:.0f}%) {c:+.1f}" for g, n, b, c, _ in by_cell[-5:])
        )
        record["edits"][name] = {
            "change": change,
            "by_op": by_op,
            "by_carry": by_carry,
            "by_cell": by_cell,
            "by_format": by_format,
        }

    # ---- dimensions read by deleted gate / up weights
    reads = sorted({read for name in args.edit for read in read_dimensions(deletion_entries(rows, name), hidden)})
    report(f"deleted reads (layer, projection, neuron, input dimension): {reads}")
    layers = sorted({layer for layer, _, _, _ in reads})
    activations = residual_at_digits(model, tokenizer.pad_token_id, problems, layers, args.batch_size)
    flags, places, gold_digits, operations = [], [], [], []
    for problem in problems:
        item = problem["item"]
        for (place, carry_in), digit in zip(
            synth_score.digit_flags(item["op"], item["a"], item["b"]), item["answer"], strict=True
        ):
            flags.append(f"{item['op']}|in{carry_in}")
            places.append(place)
            gold_digits.append(digit)
            operations.append(item["op"])
    final_scale = 1.0 + model.model.norm.weight.float()
    digit_ids = tokenizer.convert_tokens_to_ids(list(DIGITS))
    unembedding = model.lm_head.weight.float()
    record["dimensions"] = {}
    for dimension in sorted({read[3] for read in reads}):
        report(f"dimension {dimension}:")
        for layer in layers:
            raw, normalized = activations[layer]
            for label, values in (("raw residual", raw), ("normalized MLP input", normalized)):
                size = np.abs(values).mean(0)
                rank = int((size > size[dimension]).sum()) + 1
                column = values[:, dimension]
                report(
                    f"  L{layer} {label}: mean |x| {size[dimension]:.3f} (rank {rank} of {hidden}; median dimension "
                    f"{np.median(size):.3f}); variance explained by operation {explained(column, operations):.2f}, "
                    f"carry/borrow-in x operation {explained(column, flags):.2f}, gold digit "
                    f"{explained(column, gold_digits):.2f}, place {explained(column, places):.2f}"
                )
            column = normalized[:, dimension]
            means = {
                flag: float(np.mean([v for v, f in zip(column, flags, strict=True) if f == flag]))
                for flag in sorted(set(flags))
            }
            report(f"    L{layer} normalized mean by operation x carry/borrow-in: {means}")
            norm_scale = 1.0 + model.model.layers[layer].pre_feedforward_layernorm.weight.float()
            report(
                f"    L{layer} pre-MLP norm scale at {dimension}: {float(norm_scale[dimension]):.3f} "
                f"(median {float(norm_scale.median()):.3f})"
            )
        for layer, name, neuron, read_dimension in reads:
            if read_dimension != dimension:
                continue
            row = getattr(model.model.layers[layer].mlp, name).weight[neuron].float()
            rank = int((row.abs() > row[dimension].abs()).sum()) + 1
            report(
                f"  read by L{layer}.{name}[{neuron}]: weight {float(row[dimension]):+.4f}, rank {rank} of {hidden} by "
                f"size in that row"
            )
        lens = (unembedding[digit_ids, dimension] * final_scale[dimension]).cpu().numpy()
        report(
            "  logit lens of the unit vector at the output, digit tokens: "
            + ", ".join(f"{d} {v:+.2f}" for d, v in zip(DIGITS, lens, strict=True))
        )
        record["dimensions"][dimension] = {"logit_lens_digits": lens.tolist()}
    ablator.close()
    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump({**vars(args), "data": "synth v1 dev, validation halves"}, handle, indent=1)
    with open(os.path.join(out_dir, "anatomy.json"), "w") as handle:
        json.dump(record, handle, indent=1, default=str)
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
