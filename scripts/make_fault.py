"""Build the planted fault of the repair task: a Gemma checkpoint damaged by scaling down the most useful MLP neurons.

1. Attribution (first order, on dev): for every MLP neuron, activation x gradient of the answer-digit log-probs, summed
   over positions, i.e. how much the correct answers lose when the neuron is zeroed.
2. Search: scale the `down_proj` columns of the top-N neurons by `alpha`; N is bisected until the dev teacher-forced
   exact rate is `target` times the base model's.
3. Write the damaged checkpoint, the fault spec and the oracle inverse, then verify on dev (greedy generation): the
   damage, that the guard accepts the exact inverse, and that the inverse restores the base results item by item.
Only dev is used; held-out is never read. The spec and checkpoint stay outside the repo and the agent's reach.

    python scripts/make_fault.py --out-dir ~/wsp_runs/fault1
"""

import argparse
import json
import os
import random
import shutil
import sys

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from wsp import model as wsp_model
from wsp.harness.service.hf import HFService
from wsp.harness.state.edits import BaseWeights, EditStore
from wsp.synth import data as synth_data
from wsp.synth import score as synth_score

DEVICE = wsp_model.default_device()


def _free_memory() -> None:
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


GENERIC_TEXTS = [
    "The committee met on Tuesday to discuss the new library and its opening hours.",
    "Water boils at a lower temperature on a mountain than at sea level.",
    "She opened the window, and the smell of fresh bread drifted in from the street below.",
    "In 1969 two astronauts walked on the surface of the Moon while a third waited in orbit.",
    "The recipe calls for flour, two eggs, a pinch of salt and a cup of milk.",
    "Please send the report to the whole team before the meeting on Friday afternoon.",
    "A river carries sand and small stones downstream and drops them where the current slows.",
    "He practiced the violin every evening until his fingers learned the piece by heart.",
]


def down_proj_name(layer: int) -> str:
    return f"model.layers.{layer}.mlp.down_proj.weight"


def answer_digit_targets(tokenizer, items):
    """(prompt ids, answer digit ids) per item, built exactly as the teacher-forced scorer builds them."""
    digit_ids = tokenizer.convert_tokens_to_ids(list("0123456789"))
    return [
        (
            tokenizer(synth_score.render(tokenizer, item, "prefill"), add_special_tokens=True)["input_ids"],
            [digit_ids[int(character)] for character in item["answer"]],
        )
        for item in items
    ]


def neuron_attribution(tokenizer, items, batch_size=16):
    """Per layer, per neuron: sum over items and positions of activation x d(answer log-prob)/d(activation)."""
    model = wsp_model.load_model(DEVICE, "float32")
    model.eval()
    activations = {}

    def capture(layer):
        def hook(module, args):
            args[0].retain_grad()
            activations[layer] = args[0]

        return hook

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(capture(index)) for index, layer in enumerate(model.model.layers)
    ]
    total = {index: torch.zeros(model.config.intermediate_size, device=DEVICE) for index in range(len(handles))}
    sequences = answer_digit_targets(tokenizer, items)
    pad_id = tokenizer.pad_token_id or 0
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        rows = [prompt + digits for prompt, digits in batch]
        longest = max(map(len, rows))
        input_ids = torch.tensor([row + [pad_id] * (longest - len(row)) for row in rows], device=DEVICE)
        mask = torch.tensor([[1] * len(row) + [0] * (longest - len(row)) for row in rows], device=DEVICE)
        logits = model(input_ids=input_ids, attention_mask=mask).logits
        answer_logprob = 0.0
        for row_index, (prompt, digits) in enumerate(batch):
            positions = torch.arange(len(prompt) - 1, len(prompt) - 1 + len(digits), device=DEVICE)
            log_probs = torch.log_softmax(logits[row_index, positions].float(), dim=-1)
            answer_logprob = answer_logprob + log_probs[torch.arange(len(digits)), torch.tensor(digits)].sum()
        model.zero_grad()
        answer_logprob.backward()
        for layer, activation in activations.items():
            contribution = (activation * activation.grad * mask[:, :, None]).sum(dim=(0, 1))
            total[layer] += contribution.detach()
        activations.clear()
    for handle in handles:
        handle.remove()
    del model
    _free_memory()
    return {layer: values.cpu().numpy() for layer, values in total.items()}


def ranked_neurons(attribution):
    """All (layer, neuron) pairs, most useful first."""
    pairs = [
        (layer, index, float(value)) for layer, values in attribution.items() for index, value in enumerate(values)
    ]
    return sorted(pairs, key=lambda pair: -pair[2])


def scale_columns(model, original, neurons, alpha):
    """Set down_proj columns of `neurons` to alpha x their original values (computed in float32, rounded to bf16)."""
    by_layer = {}
    for layer, index, _ in neurons:
        by_layer.setdefault(layer, []).append(index)
    with torch.no_grad():
        for layer, values in original.items():  # undo any earlier damage first, in every layer
            model.model.layers[layer].mlp.down_proj.weight.copy_(values)
        for layer, indices in by_layer.items():
            weight = model.model.layers[layer].mlp.down_proj.weight
            weight[:, indices] = (original[layer][:, indices].float() * alpha).to(weight.dtype)


def tf_exact_rate(model, tokenizer, items):
    records = synth_score.teacher_forced(model, tokenizer, items, batch_size=32, log=lambda *_: None)
    return float(np.mean([record["tf_exact"] for record in records]))


def mean_token_logprob(model, tokenizer, texts):
    """Mean log-prob per token of ordinary sentences, as a check that the damage is not general."""
    values = []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
        with torch.no_grad():
            logits = model(input_ids=ids).logits.float()
        log_probs = torch.log_softmax(logits[0, :-1], dim=-1)
        values.append(float(log_probs[torch.arange(ids.shape[1] - 1), ids[0, 1:]].mean()))
    return float(np.mean(values))


def generation_accuracy(service, which, items):
    rows = service._generate_one(which, items, 64)
    return float(np.mean([row["correct"] for row in rows])), [row["correct"] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.3, help="scale applied to the chosen neurons' columns")
    parser.add_argument("--target", type=float, default=0.5, help="damaged / base teacher-forced exact rate to reach")
    parser.add_argument("--attribution-items", type=int, default=480)
    parser.add_argument("--search-items", type=int, default=400)
    parser.add_argument("--verify-items", type=int, default=1000)
    args = parser.parse_args()
    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    if os.path.exists(out_dir):
        sys.exit(f"{out_dir} exists: a fault is never overwritten")
    os.makedirs(out_dir)

    dev = synth_data.load("v1", "dev")
    rng = random.Random(args.seed)
    rng.shuffle(dev)
    attribution_items = dev[: args.attribution_items]
    search_items = dev[args.attribution_items : args.attribution_items + args.search_items]
    verify_items = dev[-args.verify_items :]
    tokenizer = wsp_model.load_tokenizer()

    print("attribution ...")
    ranking = ranked_neurons(neuron_attribution(tokenizer, attribution_items))

    print("search ...")
    model = wsp_model.load_model(DEVICE)
    original = {index: layer.mlp.down_proj.weight.detach().clone() for index, layer in enumerate(model.model.layers)}
    base_rate = tf_exact_rate(model, tokenizer, search_items)
    low, high = 1, 4000
    history = []
    while high - low > max(2, low // 20):
        middle = (low + high) // 2
        scale_columns(model, original, ranking[:middle], args.alpha)
        rate = tf_exact_rate(model, tokenizer, search_items)
        history.append({"neurons": middle, "tf_exact": round(rate, 4)})
        print(f"  N={middle}: tf_exact {rate:.3f} (base {base_rate:.3f})")
        low, high = (middle, high) if rate > args.target * base_rate else (low, middle)
    chosen = ranking[:high]
    fluency_base = mean_token_logprob(model, tokenizer, GENERIC_TEXTS)
    scale_columns(model, original, chosen, args.alpha)
    fluency_damaged = mean_token_logprob(model, tokenizer, GENERIC_TEXTS)
    layers = sorted({layer for layer, _, _ in chosen})
    del model
    _free_memory()

    print(f"writing the damaged checkpoint: {len(chosen)} neurons in layers {layers}")
    base_dir = wsp_model.ensure_model()
    damaged_dir = os.path.join(out_dir, "damaged")
    shutil.copytree(base_dir, damaged_dir)
    weights_path = os.path.join(damaged_dir, "model.safetensors")
    os.remove(weights_path)
    state = load_file(os.path.join(base_dir, "model.safetensors"))
    base_tensors = {down_proj_name(layer): state[down_proj_name(layer)].clone() for layer in layers}
    for layer in layers:
        indices = [index for chosen_layer, index, _ in chosen if chosen_layer == layer]
        tensor = state[down_proj_name(layer)]
        tensor[:, indices] = (tensor[:, indices].float() * args.alpha).to(tensor.dtype)
    save_file(state, weights_path, metadata={"format": "pt"})

    print("verifying on dev ...")
    base_service = HFService(verify_items, log=lambda *_: None)
    base_accuracy, base_correct = generation_accuracy(base_service, "original", verify_items)
    del base_service
    _free_memory()
    damaged_service = HFService(verify_items, model_dir=damaged_dir, log=lambda *_: None)
    damaged_accuracy, damaged_correct = generation_accuracy(damaged_service, "original", verify_items)
    store = EditStore(BaseWeights(weights_path), os.path.join(out_dir, "oracle_edits"))
    for layer in layers:
        store.save_edit(down_proj_name(layer), base_tensors[down_proj_name(layer)].float().numpy())
    damaged_service.sync(store)
    oracle_accuracy, oracle_correct = generation_accuracy(damaged_service, "edited", verify_items)

    ratio = damaged_accuracy / base_accuracy
    spec = {
        "seed": args.seed,
        "alpha": args.alpha,
        "target_ratio": args.target,
        "neurons": {
            str(layer): sorted(index for chosen_layer, index, _ in chosen if chosen_layer == layer) for layer in layers
        },
        "n_neurons": len(chosen),
        "search": history,
        "dev_verify_items": len(verify_items),
        "exact_base": base_accuracy,
        "exact_damaged": damaged_accuracy,
        "exact_oracle_inverse": oracle_accuracy,
        "damaged_over_base": ratio,
        "oracle_matches_base_item_by_item": oracle_correct == base_correct,
        "mean_token_logprob_ordinary_text": {"base": fluency_base, "damaged": fluency_damaged},
        "damaged_checkpoint": damaged_dir,
        "inverse": "write the base values of the affected down_proj tensors back (store.save_edit)",
    }
    json.dump(spec, open(os.path.join(out_dir, "spec.json"), "w"), indent=1)
    print(json.dumps({key: value for key, value in spec.items() if key != "neurons"}, indent=1))
    if not 0.35 <= ratio <= 0.65 or not spec["oracle_matches_base_item_by_item"]:
        sys.exit("the fault is outside the target range or the inverse does not restore the base model")


if __name__ == "__main__":
    main()
