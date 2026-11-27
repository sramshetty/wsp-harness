"""First-order estimates of deleting single MLP weights, for `attribute`.

The objective J is the gold answer digit's margin over the best other token, clipped to +/-2, averaged over each
operation's answer digits and then over operations. dJ/dW is built from activation gradients and inputs
(`interp.attribution.weight_gradients`) on a temporary float32 copy of the edited model whose weights never require a
gradient; deleting entry W_ij changes J by about -W_ij * dJ/dW_ij (scaling it by f, by (1 - f) times that)."""

from __future__ import annotations

import copy
import json
import os

import numpy as np

from wsp.harness.interp import attribution, encoding

from typing import TYPE_CHECKING
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.service.hf import HFService
    from wsp.harness.state.edits import EditStore

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
MARGIN_CLIP = 2.0
SHOWN = 20


def tensor_name(layer: int, projection: str) -> str:
    """The model's name of an MLP projection weight."""
    return f"model.layers.{layer}.mlp.{projection}.weight"


def run_attribute(service: HFService, request: Json, store: EditStore, out_dir: str) -> Json:
    """Estimate every allowed entry, keep the `top` with the largest predicted gain, and write them as screen
    candidates too."""
    import torch

    os.makedirs(out_dir, exist_ok=True)
    service.sync(store)
    items = [service.items[problem_id] for problem_id in request["problems"]]
    by_operation: dict[str, list[dict]] = {}
    for problem in encoding.encode_all(service.tok, items):
        by_operation.setdefault(problem["item"]["op"], []).append(problem)
    model = copy.deepcopy(service.edit).float()
    try:
        pad_id = service.tok.pad_token_id if service.tok.pad_token_id is not None else 0
        gradients = attribution.weight_gradients(model, pad_id, by_operation, 16, "margin", MARGIN_CLIP)
        allowed = set(request["tensors"]) if request.get("tensors") else None
        neurons: dict[int, list[int]] = {}
        for label in request.get("neurons") or []:
            layer, index = (int(part) for part in label.lstrip("L").split("."))
            neurons.setdefault(layer, []).append(index)
        parameters = dict(model.named_parameters())
        names, positions, estimates = [], [], []
        for (layer, projection), gradient in gradients.items():
            name = tensor_name(layer, projection)
            if (allowed is not None and name not in allowed) or (neurons and layer not in neurons):
                continue
            estimate = -(parameters[name] * gradient)  # predicted change of J when the entry is deleted
            if neurons:  # keep only the neurons' rows (gate, up) or columns (down)
                selected = torch.tensor(neurons[layer], device=estimate.device)
                restricted = torch.full_like(estimate, float("-inf"))
                if projection == "down_proj":
                    restricted[:, selected] = estimate[:, selected]
                else:
                    restricted[selected] = estimate[selected]
                estimate = restricted
            flat = estimate.flatten()
            count = min(request["top"], flat.numel())
            values, entries = flat.topk(count)
            keep = torch.isfinite(values)
            names += [name] * int(keep.sum())
            positions += entries[keep].tolist()
            estimates += values[keep].tolist()
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    order = np.argsort(-np.asarray(estimates))[: request["top"]]
    top = [{"tensor": names[i], "entry": int(positions[i]), "estimate": round(float(estimates[i]), 7)} for i in order]
    candidates = [
        {
            "name": f"{row['tensor']}[{row['entry']}]",
            "spec": [{"tensor": row["tensor"], "entries": [row["entry"]], "factor": 0}],
        }
        for row in top
    ]
    with open(os.path.join(out_dir, "top.json"), "w") as file:
        json.dump(top, file, indent=1)
    with open(os.path.join(out_dir, "candidates.json"), "w") as file:
        json.dump(candidates, file)
    return {
        "ok": True,
        "type": "attribute",
        "problems": sum(len(problems) for problems in by_operation.values()),
        "objective": f"gold-digit margin clipped to +/-{MARGIN_CLIP:g}, averaged per operation, then over operations",
        "entries_kept": len(top),
        "top": top[:SHOWN],
    }
