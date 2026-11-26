"""Fine-grained edits: delete (zero) individual MLP weights chosen by their effect, in the spirit of deletion tuning but
without training a mask, inside neuron sets that interpretability points to.

Offline; dev only (held-out is not read). Same per-operation selection / validation halves as `community_stack.py`.
  1. Objective J, averaged within each operation's selection half, then over operations: the gold digit's log-prob
     (`--objective logprob`), or its margin over the best other token clipped to +/- `--margin-clip`
     (`--objective margin`). The log-prob can be raised by making the model less confident everywhere, which costs
     accuracy; the clipped margin moves only with the decision.
  2. First-order score of every MLP weight w (gate and up rows: what a neuron reads; down columns: what it writes):
     -w * dJ/dw, the predicted change of J when w is zeroed. dJ/dW is built from activation gradients and inputs
     (sum over tokens of dJ/d(output) x input); no weight is ever updated from it.
  3. Candidate sets (arms): `community` (the neurons of a community stack, default greedy-9), `feeders` (the top
     `--n-feeders` feeders of that stack from `error_neurons.py`), `community+feeders`, `pool` (all neurons of the
     stacking pool), `global` (every neuron), and `random` (random weights of the community set, no scores).
  4. Two ways to pick the k weights of an arm:
       - `first`: the k best first-order scores (optionally at most `--per-neuron-cap` per neuron);
       - `measured`: the `--n-measured` best first-order candidates are each deleted alone and J is measured on a
         subsample of the selection halves; the k with the best measured change are deleted together.
  5. Each arm's k is chosen on the selection halves (pooled exact rate; no operation below -`--max-op-loss`); the chosen
     edits are scored on the validation halves (teacher-forced and greedy generation) per operation.
  `--base-stack` first applies a community stack's neuron scalings as weight edits, so deletions are searched on top of
  it; gains are then reported against that edited model, and the validation total also against the unedited one.

Usage:
    uv run --no-sync python scripts/weight_deletions.py --stack-dir ~/wsp_runs/community_stack/all_ops \\
        --screen-dir ~/wsp_runs/community_edits/mul --neurons ~/wsp_runs/error_neurons/v1/neurons.json \\
        --out-dir ~/wsp_runs/weight_deletions/v2
"""

import argparse
import json
import os
import time
from typing import Any

import numpy as np
import torch

from wsp import model as wsp_model
from wsp.harness.interp import attribution, community_map, encoding, neuron_edits, screening


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stack-dir", required=True, help="output folder of community_stack.py (all operations)")
    parser.add_argument("--screen-dir", required=True, help="output folder of community_edits.py (for the pool)")
    parser.add_argument("--neurons", default=None, help="neurons.json of error_neurons.py (for the feeders)")
    parser.add_argument("--stack", default="greedy-9", help="the community stack whose neurons form the community set")
    parser.add_argument("--base-stack", default=None, help="apply this stack's scalings first and search on top")
    parser.add_argument("--out-dir", required=True, help="folder for the results (outside the repo)")
    parser.add_argument("--ops", nargs="+", default=["add", "sub", "mul"], help="operations of the objective")
    parser.add_argument(
        "--arms", nargs="+", default=["community", "feeders", "community+feeders", "pool", "global", "random"]
    )
    parser.add_argument("--kinds", nargs="+", default=["reads", "writes"], choices=list(attribution.KINDS))
    parser.add_argument("--modes", nargs="+", default=["first", "measured"], choices=["first", "measured"])
    parser.add_argument("--ks", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128], help="weights deleted")
    parser.add_argument("--n-feeders", type=int, default=50, help="feeders taken from neurons.json")
    parser.add_argument("--per-neuron-cap", type=int, default=0, help="most deletions per neuron (0 = no cap)")
    parser.add_argument("--n-measured", type=int, default=128, help="candidates measured one by one")
    parser.add_argument("--measure-problems", type=int, default=200, help="selection problems per operation measured")
    parser.add_argument("--max-op-loss", type=float, default=0.5, help="largest selection loss of any operation (pts)")
    parser.add_argument("--batch-size", type=int, default=32, help="problems per backward pass")
    parser.add_argument("--eval-batch-size", type=int, default=64, help="sequences per forward pass")
    parser.add_argument("--max-new-tokens", type=int, default=12, help="tokens generated per problem")
    parser.add_argument("--objective", choices=("logprob", "margin"), default="margin", help="what J measures")
    parser.add_argument("--margin-clip", type=float, default=2.0, help="the margin is clipped to +/- this")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


# ---------------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main() -> None:
    """Score the weights, choose deletions per arm on selection, report them on validation."""
    args = parse_args()
    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    started = time.time()
    lines: list[str] = []

    def report(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    stack_dir, screen_dir = os.path.expanduser(args.stack_dir), os.path.expanduser(args.screen_dir)
    screen_config = json.load(open(os.path.join(screen_dir, "config.json")))
    tokenizer = wsp_model.load_tokenizer()
    model = wsp_model.load_model(dtype="float32")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    width = model.model.layers[0].mlp.down_proj.in_features

    halves = encoding.build_halves(tokenizer, args.ops, screen_config["seed"])
    selection = {operation: pair[0] for operation, pair in halves.items()}
    validation = {operation: pair[1] for operation, pair in halves.items()}
    saved = json.load(open(os.path.join(stack_dir, "stacks.json")))
    stack = next(entry for entry in saved if entry.get("name") == args.stack)
    community = sorted(community_map.parse_label(text, width) for text in stack["combination"])
    candidates = json.load(open(os.path.join(screen_dir, "candidates.json")))
    pool = sorted(
        {
            community_map.parse_label(text, width)
            for entry in saved[-1]["pool"]
            for text in candidates[entry["row"]["candidate"]]["members"]
        }
    )
    feeders: list[int] = []
    if args.neurons:
        listed = json.load(open(os.path.expanduser(args.neurons)))["feeders"][: args.n_feeders]
        feeders = sorted(community_map.parse_label(text, width) for text in listed)
    sets: dict[str, list[int] | None] = {
        "community": community,
        "feeders": feeders,
        "community+feeders": sorted(set(community) | set(feeders)),
        "pool": pool,
        "global": None,
        "random": community,
    }
    report(
        f"objective ops {args.ops}; community {args.stack} ({len(community)} neurons), feeders {len(feeders)}, pool "
        f"{len(pool)}; arms {args.arms}; kinds {args.kinds}; modes {args.modes}; ks {args.ks}; per-neuron cap "
        f"{args.per_neuron_cap}; base stack {args.base_stack}; objective {args.objective} (clip {args.margin_clip:g})"
    )

    ablator = neuron_edits.Ablator(model, width, tokenizer.pad_token_id, args.eval_batch_size)
    validation_items = {operation: [problem["item"] for problem in validation[operation]] for operation in args.ops}

    def generate() -> dict[str, np.ndarray]:
        return {
            operation: screening.generation_exact(
                model, tokenizer, ablator, items, {}, args.eval_batch_size, args.max_new_tokens
            )
            for operation, items in validation_items.items()
        }

    original_generation = generate() if args.base_stack else None
    if args.base_stack:
        base_combination = next(entry for entry in saved if entry.get("name") == args.base_stack)["combination"]
        neuron_edits.apply_stack(model, base_combination)
        report(f"applied {args.base_stack} ({len(base_combination)} neuron scalings) before the search")

    base_selection = {operation: screening.score(ablator, items) for operation, items in selection.items()}
    base_validation = {operation: screening.score(ablator, items) for operation, items in validation.items()}
    measure_set = {operation: items[: args.measure_problems] for operation, items in selection.items()}
    base_measure_value = screening.measure_objective(ablator, measure_set, args.objective, args.margin_clip)
    base_generation = generate()

    gradients = attribution.weight_gradients(
        model, tokenizer.pad_token_id, selection, args.batch_size, args.objective, args.margin_clip
    )
    deleter = neuron_edits.Deleter(model)
    scores = {key: -deleter.tensor(key).detach() * gradient for key, gradient in gradients.items()}
    del gradients
    report(f"scores done ({time.time() - started:.0f} s)")

    def evaluate(problems: dict[str, list[dict]], base: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, Any]]:
        return screening.evaluate_operations(ablator, problems, base, {})

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    rows: list[dict] = []
    report("arm | kind | mode | candidates | k (neurons touched) | selection exact all; per op")
    for arm in args.arms:
        neurons = sets[arm]
        if neurons is not None and not neurons:
            continue
        for kind in args.kinds:
            keys, entries, values, owners = attribution.candidate_entries(scores, kind, neurons, width)
            for mode in ["random"] if arm == "random" else args.modes:
                order = torch.empty(0, dtype=torch.long, device=values.device)
                if mode == "measured":
                    measured_pool = attribution.capped_top(values, owners, args.n_measured, args.per_neuron_cap)
                    measured = []
                    for index in measured_pool.tolist():
                        deleter.delete(keys, entries[:, [index]])
                        value = screening.measure_objective(ablator, measure_set, args.objective, args.margin_clip)
                        deleter.restore()
                        measured.append(value - base_measure_value)
                    measured_tensor = torch.tensor(measured, device=values.device)
                    ranking = torch.argsort(measured_tensor, descending=True)
                    order = measured_pool[ranking][measured_tensor[ranking] > 0]
                    correlation = np.corrcoef(values[measured_pool].cpu().numpy(), np.array(measured))[0, 1]
                    report(
                        f"  {arm} {kind} measured one by one: {len(measured)} candidates, {len(order)} raise J alone; "
                        f"correlation of first-order and measured change {correlation:.2f}"
                    )
                seen_sizes = set()
                for k in args.ks:
                    if mode == "random":
                        pick = torch.randperm(values.numel(), generator=generator)[:k].to(values.device)
                    elif mode == "first":
                        pick = attribution.capped_top(values, owners, k, args.per_neuron_cap)
                    else:
                        pick = order[:k]
                    if pick.numel() == 0 or pick.numel() in seen_sizes:
                        continue
                    seen_sizes.add(pick.numel())
                    deleter.delete(keys, entries[:, pick])
                    result = evaluate(selection, base_selection)
                    deleter.restore()
                    acceptable = all(result[op]["exact_points"][0] >= -args.max_op_loss for op in args.ops)
                    row = {
                        "arm": arm,
                        "kind": kind,
                        "mode": mode,
                        "candidates": int(values.numel()),
                        "k": int(pick.numel()),
                        "neurons_touched": int(owners[pick].unique().numel()),
                        "selection": result,
                        "acceptable": acceptable,
                        "keys": keys,
                        "pick": entries[:, pick].cpu(),
                    }
                    rows.append(row)
                    per_op = "; ".join(f"{op} {result[op]['exact_points'][0]:+.2f}" for op in args.ops)
                    report(
                        f"  {arm:17s} | {kind:6s} | {mode:8s} | {values.numel():9d} | {pick.numel():4d} "
                        f"({row['neurons_touched']}) | {result['all']['exact_points'][0]:+.2f}; {per_op}"
                        f"{'' if acceptable else ' (rejected)'}"
                    )
            del keys, entries, values, owners

    # ---- validation of each arm's best acceptable k
    report("validation (each arm, kind and mode at its best acceptable selection k): teacher-forced, then generation")
    for arm in args.arms:
        for kind in args.kinds:
            for mode in ["random"] if arm == "random" else args.modes:
                options = [
                    row
                    for row in rows
                    if row["arm"] == arm and row["kind"] == kind and row["mode"] == mode and row["acceptable"]
                ]
                if not options:
                    report(f"  {arm:17s} {kind:6s} {mode:8s}: no acceptable k")
                    continue
                best = max(options, key=lambda row: row["selection"]["all"]["exact_points"][0])
                deleter.delete(best["keys"], best["pick"].to(scores[best["keys"][0]].device))
                teacher_forced = evaluate(validation, base_validation)
                generated = generate()
                deleter.restore()
                changes = {op: screening.paired(100 * (generated[op] - base_generation[op])) for op in args.ops}
                changes["all"] = screening.pooled_change(generated, base_generation, args.ops)
                total_text = ""
                if original_generation is not None:
                    total = screening.pooled_change(generated, original_generation, args.ops)
                    best["generation_vs_unedited"] = total
                    total_text = f" | vs unedited {total[0]:+.2f}±{total[1]:.2f}"
                best["validation"] = teacher_forced
                best["generation"] = changes
                report(
                    f"  {arm:17s} {kind:6s} {mode:8s} k {best['k']:4d} ({best['neurons_touched']} neurons) | "
                    f"selection {best['selection']['all']['exact_points'][0]:+.2f} | "
                    f"validation TF {teacher_forced['all']['exact_points'][0]:+.2f} | "
                    f"generation {changes['all'][0]:+.2f}±{changes['all'][1]:.2f}; "
                    + "; ".join(f"{op} {changes[op][0]:+.2f}" for op in args.ops)
                    + total_text
                )
    if original_generation is not None:
        stack_only = screening.pooled_change(base_generation, original_generation, args.ops)
        report(f"  ({args.base_stack} alone vs unedited, generation: {stack_only[0]:+.2f}±{stack_only[1]:.2f})")
    ablator.close()

    report(f"elapsed {time.time() - started:.0f} s")
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump({**vars(args), "screen": screen_config, "data": "synth v1 dev"}, handle, indent=1)
    with open(os.path.join(out_dir, "results.json"), "w") as handle:
        json.dump(
            [
                {
                    **{key: value for key, value in row.items() if key not in ("keys", "pick")},
                    "deleted": [
                        [f"L{row['keys'][key][0]}.{row['keys'][key][1]}", int(position)]
                        for key, position in row["pick"].T.tolist()
                    ],
                }
                for row in rows
            ],
            handle,
        )
    with open(os.path.join(out_dir, "summary.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
