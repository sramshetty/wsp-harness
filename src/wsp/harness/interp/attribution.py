"""Attribution with activation gradients (no weight is ever updated): MLP neurons by |activation x gradient| on chosen
answer digits, the feeders of a set of neurons, and first-order estimates of deleting single weights."""

from collections import defaultdict
from typing import Any
import argparse
import numpy as np
import torch
from wsp.harness.interp import encoding, neuron_edits


def attribute(
    model: Any,
    problems: list[dict],
    top_k: int,
    attribute_to: str,
) -> list[dict]:
    """Per-digit attribution units: the top-k neurons per layer by |activation x gradient of the target log-prob|.

    Args:
        model: the float32 model with frozen parameters.
        problems: encoded problems.
        top_k: neurons kept per layer.
        attribute_to: "gold" (the correct digit) or "top" (the model's top prediction at that position).

    Returns:
        One dict per digit: problem index, place (0 = units digit), whether the teacher-forced digit is right, the
        gold log-prob, and `neurons`, an int array [layers, top_k] of neuron indexes.
    """
    layers = model.model.layers
    device = next(model.parameters()).device
    activations: dict[int, torch.Tensor] = {}

    def keep(layer_index: int) -> Any:
        def hook(_module: Any, args: tuple) -> None:
            activations[layer_index] = args[0]

        return hook

    handles = [layer.mlp.down_proj.register_forward_pre_hook(keep(index)) for index, layer in enumerate(layers)]
    units = []
    try:
        for problem_index, problem in enumerate(problems):
            ids = problem["ids"]
            embeddings = model.get_input_embeddings()(torch.tensor([ids], device=device)).detach().requires_grad_(True)
            log_probs = torch.log_softmax(model(inputs_embeds=embeddings).logits[0].float(), -1)
            stacked = [activations[index] for index in range(len(layers))]
            positions = problem["positions"]
            for digit_index, position in enumerate(positions):
                gold = ids[position + 1]
                top = int(log_probs[position].argmax())
                target = gold if attribute_to == "gold" else top
                gradients = torch.autograd.grad(log_probs[position, target], stacked, retain_graph=True)
                scores = torch.stack(
                    [
                        (stacked[index][0, position] * gradients[index][0, position]).abs()
                        for index in range(len(layers))
                    ]
                )
                units.append(
                    {
                        "problem": problem_index,
                        "place": len(positions) - 1 - digit_index,
                        "right": top == gold,
                        "gold_log_prob": log_probs[position, gold].item(),
                        "neurons": scores.topk(top_k, dim=-1).indices.cpu().numpy(),
                    }
                )
            if problem_index % 200 == 0:
                print(f"  attributed {problem_index}/{len(problems)} problems", flush=True)
    finally:
        for handle in handles:
            handle.remove()
    return units


def select_units(units: list[dict], problems: list[dict], args: argparse.Namespace) -> list[dict]:
    """The units that match the operation, place and correctness filters."""
    selected = []
    for unit in units:
        if problems[unit["problem"]]["item"]["op"] not in args.ops:
            continue
        if args.places is not None and unit["place"] not in args.places:
            continue
        if args.only == "right" and not unit["right"]:
            continue
        if args.only == "wrong" and unit["right"]:
            continue
        selected.append(unit)
    return selected


def neuron_sets(units: list[dict], width: int) -> list[set[int]]:
    """Each unit's top-k neurons as flat indexes (layer * width + neuron)."""
    sets = []
    for unit in units:
        layer_offsets = (np.arange(unit["neurons"].shape[0]) * width)[:, None]
        sets.append(set((unit["neurons"] + layer_offsets).flatten().tolist()))
    return sets


def feeders(
    model: Any,
    pad_id: int,
    problems: list[dict],
    wrong_units: set[tuple[int, int]],
    members: list[int],
    width: int,
    batch_size: int,
) -> np.ndarray:
    """|activation x dT/d(activation)| summed over the wrong units, T = the community's first-order contribution.

    Args:
        model: the float32 model with frozen parameters.
        pad_id: padding token id.
        problems: encoded problems.
        wrong_units: (problem index, digit index) of the wrong units.
        members: the community's flat neuron indexes.
        width: MLP neurons per layer.
        batch_size: problems per pass.

    Returns:
        Score per flat neuron (members set to zero).
    """
    device = next(model.parameters()).device
    layers = model.model.layers
    captured: dict[int, torch.Tensor] = {}

    def keep(index: int) -> Any:
        def hook(_module: Any, inputs: tuple) -> None:
            captured[index] = inputs[0]

        return hook

    handles = [layer.mlp.down_proj.register_forward_pre_hook(keep(index)) for index, layer in enumerate(layers)]
    member_layers: dict[int, list[int]] = defaultdict(list)
    for neuron in members:
        member_layers[neuron // width].append(neuron % width)
    scores = torch.zeros(len(layers) * width, device=device)
    try:
        for start in range(0, len(problems), batch_size):
            batch = problems[start : start + batch_size]
            selected = [
                (row, digit, position)
                for row, problem in enumerate(batch)
                for digit, position in enumerate(problem["positions"])
                if (start + row, digit) in wrong_units
            ]
            if not selected:
                continue
            length = max(len(problem["ids"]) for problem in batch)
            input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), length), dtype=torch.long, device=device)
            for row, problem in enumerate(batch):
                input_ids[row, : len(problem["ids"])] = torch.tensor(problem["ids"], device=device)
                mask[row, : len(problem["ids"])] = 1
            embeddings = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
            hidden = model.model(inputs_embeds=embeddings, attention_mask=mask).last_hidden_state
            stacked = [captured[index] for index in range(len(layers))]
            rows = torch.tensor([row for row, _, _ in selected], device=device)
            positions = torch.tensor([position for _, _, position in selected], device=device)
            targets = torch.tensor([batch[row]["ids"][position + 1] for row, _, position in selected], device=device)
            log_probs = torch.log_softmax(model.lm_head(hidden[rows, positions]).float(), -1)
            objective = log_probs.gather(1, targets[:, None]).sum()
            member_tensors = [stacked[layer] for layer in member_layers]
            gradients = torch.autograd.grad(objective, member_tensors, create_graph=True)
            contribution = hidden.new_zeros(())
            for layer, activation, gradient in zip(member_layers, member_tensors, gradients, strict=True):
                columns = torch.tensor(member_layers[layer], device=device)
                contribution = (
                    contribution
                    + (activation[rows, positions][:, columns] * gradient[rows, positions][:, columns]).sum()
                )
            upstream = torch.autograd.grad(contribution, stacked)
            for layer in range(len(layers)):
                part = (stacked[layer] * upstream[layer]).abs().sum(dim=(0, 1))
                scores[layer * width : (layer + 1) * width] += part.detach()
    finally:
        for handle in handles:
            handle.remove()
    scores[torch.tensor(members, device=device)] = 0
    return scores.cpu().numpy()


@torch.no_grad()
def digit_activations(
    model: Any,
    pad_id: int,
    problems: list[dict],
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """MLP activations at every digit position, and whether the digit is right.

    Returns:
        (activations [units, layers * width] float32, right [units] bool, problem index per unit), units in problem
        order and, within a problem, from the first digit to the last.
    """
    device = next(model.parameters()).device
    layers = model.model.layers
    captured: dict[int, torch.Tensor] = {}

    def keep(index: int) -> Any:
        def hook(_module: Any, inputs: tuple) -> None:
            captured[index] = inputs[0]

        return hook

    handles = [layer.mlp.down_proj.register_forward_pre_hook(keep(index)) for index, layer in enumerate(layers)]
    rows, right, owner = [], [], []
    try:
        for start in range(0, len(problems), batch_size):
            batch = problems[start : start + batch_size]
            length = max(len(problem["ids"]) for problem in batch)
            input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((len(batch), length), dtype=torch.long, device=device)
            for row, problem in enumerate(batch):
                input_ids[row, : len(problem["ids"])] = torch.tensor(problem["ids"], device=device)
                mask[row, : len(problem["ids"])] = 1
            hidden = model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
            for row, problem in enumerate(batch):
                positions = torch.tensor(problem["positions"], device=device)
                targets = torch.tensor(
                    [problem["ids"][position + 1] for position in problem["positions"]], device=device
                )
                predicted = model.lm_head(hidden[row, positions]).argmax(-1)
                stacked = torch.cat([captured[index][row, positions] for index in range(len(layers))], dim=-1)
                rows.append(stacked.float().cpu().numpy())
                right.extend((predicted == targets).tolist())
                owner.extend([start + row] * len(problem["positions"]))
    finally:
        for handle in handles:
            handle.remove()
    return np.concatenate(rows), np.array(right), owner


def contrast(
    activations: np.ndarray,
    right: np.ndarray,
    strata: list[str],
    min_per_group: int,
) -> tuple[np.ndarray, int]:
    """Standardized wrong-minus-right activation difference per neuron, averaged over strata (harmonic-size weights).

    Returns:
        (effect per neuron, number of strata used).
    """
    groups: dict[str, list[int]] = defaultdict(list)
    for index, stratum in enumerate(strata):
        groups[stratum].append(index)
    total = np.zeros(activations.shape[1])
    weight_sum = 0.0
    used = 0
    for members in groups.values():
        members_array = np.array(members)
        wrong_rows = members_array[~right[members_array]]
        right_rows = members_array[right[members_array]]
        if len(wrong_rows) < min_per_group or len(right_rows) < min_per_group:
            continue
        wrong_values, right_values = activations[wrong_rows], activations[right_rows]
        pooled = np.sqrt((wrong_values.var(0, ddof=1) + right_values.var(0, ddof=1)) / 2) + 1e-6
        weight = 1.0 / (1.0 / len(wrong_rows) + 1.0 / len(right_rows))
        total += weight * (wrong_values.mean(0) - right_values.mean(0)) / pooled
        weight_sum += weight
        used += 1
    return total / max(weight_sum, 1e-9), used


def weight_gradients(
    model: Any,
    pad_id: int,
    halves: dict[str, list[dict]],
    batch_size: int,
    kind: str,
    clip: float,
) -> dict[tuple[int, str], torch.Tensor]:
    """dJ/dW for every MLP projection, built from activation gradients and inputs (no weight requires a gradient).

    Args:
        model: the float32 model with frozen parameters.
        pad_id: padding token id.
        halves: per operation, the encoded selection problems.
        batch_size: problems per backward pass.
        kind: the objective ("logprob" or "margin").
        clip: the margin's clip.

    Returns:
        {(layer, projection name): gradient with the weight's shape}.
    """
    device = next(model.parameters()).device
    layers = model.model.layers
    names = ("gate_proj", "up_proj", "down_proj")
    gradients = {
        (index, name): torch.zeros_like(getattr(layer.mlp, name).weight)
        for index, layer in enumerate(layers)
        for name in names
    }
    captured: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def capture(index: int, name: str) -> Any:
        def hook(_module: Any, inputs: tuple, output: torch.Tensor) -> None:
            captured[(index, name)] = (inputs[0], output)

        return hook

    handles = [
        getattr(layer.mlp, name).register_forward_hook(capture(index, name))
        for index, layer in enumerate(layers)
        for name in names
    ]
    try:
        for problems in halves.values():
            digits = sum(len(problem["positions"]) for problem in problems)
            weight = 1.0 / (digits * len(halves))  # J = mean over operations of the mean digit log-prob
            for start in range(0, len(problems), batch_size):
                batch = problems[start : start + batch_size]
                length = max(len(problem["ids"]) for problem in batch)
                input_ids = torch.full((len(batch), length), pad_id, dtype=torch.long, device=device)
                attention_mask = torch.zeros((len(batch), length), dtype=torch.long, device=device)
                for row, problem in enumerate(batch):
                    input_ids[row, : len(problem["ids"])] = torch.tensor(problem["ids"], device=device)
                    attention_mask[row, : len(problem["ids"])] = 1
                embeddings = model.get_input_embeddings()(input_ids).detach().requires_grad_(True)
                hidden = model.model(inputs_embeds=embeddings, attention_mask=attention_mask).last_hidden_state
                objective = hidden.new_zeros(())
                for row, problem in enumerate(batch):
                    positions = torch.tensor(problem["positions"], device=device)
                    targets = torch.tensor(
                        [problem["ids"][position + 1] for position in problem["positions"]], device=device
                    )
                    log_probs = torch.log_softmax(model.lm_head(hidden[row, positions]).float(), -1)
                    objective = objective + unit_objective(log_probs, targets, kind, clip).sum()
                keys = list(captured)
                output_gradients = torch.autograd.grad(objective * weight, [captured[key][1] for key in keys])
                for key, output_gradient in zip(keys, output_gradients, strict=True):
                    # dJ/dW[out, in] = sum over batch and tokens of dJ/d(output)[out] * input[in]
                    gradients[key] += torch.einsum("bto,bti->oi", output_gradient, captured[key][0].detach())
                captured.clear()
    finally:
        for handle in handles:
            handle.remove()
    return gradients


def capped_top(
    values: torch.Tensor,
    owners: torch.Tensor,
    k: int,
    cap: int,
) -> torch.Tensor:
    """Indexes of the k best positive scores, at most `cap` per neuron (0 = no cap)."""
    # Apple's mps backend has limited topk to small k, so large selections run on the CPU there
    searched = values.cpu() if values.device.type == "mps" else values
    best = torch.topk(searched, min(values.numel(), k if not cap else max(50 * k, 10_000)))
    order = best.indices[best.values > 0].to(values.device)
    if not cap:
        return order[:k]
    chosen: list[int] = []
    counts: dict[int, int] = {}
    for index in order.tolist():
        owner = int(owners[index])
        if counts.get(owner, 0) < cap:
            chosen.append(index)
            counts[owner] = counts.get(owner, 0) + 1
            if len(chosen) == k:
                break
    return torch.tensor(chosen, dtype=torch.long, device=values.device)


def unit_objective(log_probs: torch.Tensor, targets: torch.Tensor, kind: str, clip: float) -> torch.Tensor:
    """Per digit: the gold log-prob, or the gold margin over the best other token clipped to +/- clip."""
    gold = log_probs.gather(1, targets[:, None])[:, 0]
    if kind == "logprob":
        return gold
    others = log_probs.scatter(1, targets[:, None], float("-inf")).max(-1).values
    return (gold - others).clamp(-clip, clip)


def candidate_entries(
    scores: dict[tuple[int, str], torch.Tensor],
    kind: str,
    neurons: list[int] | None,
    width: int,
) -> tuple[list[tuple[int, str]], torch.Tensor, torch.Tensor, torch.Tensor]:
    """The scored weights of one kind inside a neuron set: a neuron's gate and up rows (reads) or its down column
    (writes).

    Args:
        scores: predicted gain of zeroing each weight, per (layer, projection).
        kind: "reads" or "writes".
        neurons: flat neuron indexes, or None for every neuron.
        width: MLP neurons per layer.

    Returns:
        (tensor keys; entries [2, n] = key index and flat position within that tensor; the entries' scores; the flat
        neuron each entry belongs to).
    """
    keys, key_index, position, values, owners = [], [], [], [], []
    by_layer: dict[int, list[int]] = {}
    if neurons is not None:
        for neuron in neurons:
            by_layer.setdefault(neuron // width, []).append(neuron % width)
    for (layer, name), score in scores.items():
        if name not in KINDS[kind] or (neurons is not None and layer not in by_layer):
            continue
        grid = torch.arange(score.numel(), device=score.device).view(score.shape)
        if neurons is None:
            flat = grid.flatten()
        else:
            columns = torch.tensor(by_layer[layer], device=score.device)
            flat = (grid[columns] if name != "down_proj" else grid[:, columns]).flatten()
        # gate / up weights are [neurons, hidden] (row = neuron); down weights are [hidden, neurons] (column = neuron)
        owner = flat // score.shape[1] if name != "down_proj" else flat % score.shape[1]
        keys.append((layer, name))
        key_index.append(torch.full_like(flat, len(keys) - 1))
        position.append(flat)
        values.append(score.flatten()[flat])
        owners.append(layer * width + owner)
    return keys, torch.stack([torch.cat(key_index), torch.cat(position)]), torch.cat(values), torch.cat(owners)


KINDS = {"reads": ("gate_proj", "up_proj"), "writes": ("down_proj",)}


@torch.no_grad()
def error_direction(
    model: Any,
    ablator: neuron_edits.Ablator,
    problems: dict[str, list[dict]],
) -> torch.Tensor:
    """Mean over wrong digits of (unembedding of the gold digit - unembedding of the predicted token), unit length."""
    unembedding = model.lm_head.weight.float()
    total = torch.zeros(unembedding.shape[1], device=unembedding.device)
    count = 0
    for items in problems.values():
        for problem, log_probs in zip(items, ablator.log_probs(encoding.problem_rows(items)), strict=True):
            predicted = log_probs.argmax(-1)
            for row, position in enumerate(problem["positions"]):
                gold = problem["ids"][position + 1]
                if int(predicted[row]) != gold:
                    total += unembedding[gold] - unembedding[int(predicted[row])]
                    count += 1
    return total / max(count, 1)
