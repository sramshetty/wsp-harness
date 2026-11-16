"""Test doubles for the harness (not part of the shipped package)."""

import hashlib
import json
import os

import numpy as np


class FakeService:
    """Deterministic stand-in with the real service's call shape: summaries depend on the request and the edit state,
    files are written to out_dir."""

    device = "cpu"
    D_MODEL = 16  # activations of the synthetic interpretation files
    VOCAB = 50

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = []
        self.fail_capture = False
        self.captures = []

    # ---- what the interpretation tools need
    def capture(self, which, texts, layers, sites, store):
        import torch

        self.captures.append((which, tuple(texts), tuple(layers), tuple(sites)))
        if self.fail_capture:
            raise RuntimeError("the GPU ran out of memory")
        token_ids = [[2, 2] + [3 + ord(character) % 40 for character in text] for text in texts]
        shift = 0.1 * len(store.edited()) if which == "edited" else 0.0  # edits change the activations a little
        activations = {}
        for layer in layers:
            for site in sites:
                tensors = []
                for ids in token_ids:
                    seed = hash((site, layer, tuple(ids))) % (2**31)
                    generator = torch.Generator().manual_seed(seed)
                    tensors.append(torch.randn(len(ids), self.D_MODEL, generator=generator) + shift)
                activations[(site, layer)] = tensors
        return token_ids, activations

    def unembedding(self):
        import torch

        return torch.randn(self.VOCAB, self.D_MODEL, generator=torch.Generator().manual_seed(7))

    def decode_tokens(self, token_ids):
        return [f"<{token_id}>" for token_id in token_ids]

    def run(self, request, store, out_dir, call_index):
        import time

        time.sleep(self.delay)
        self.calls.append((call_index, request["type"]))
        os.makedirs(out_dir, exist_ok=True)
        seed = int(hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        n_edit = len(store.edited())
        if request["type"] == "teacher_forced":
            lens = [min(len(text) // 4 + 2, 512) for text in request["texts"]]
            files = {}
            if request["return"].get("token_logprobs"):
                np.save(
                    os.path.join(out_dir, "token_logprobs.npy"),
                    rng.normal(-3, 1, (len(lens), max(lens))).astype(np.float32),
                )
                files["token_logprobs"] = [len(lens), max(lens)]
            hook_summary = []
            if request.get("hooks"):
                from wsp.harness.service import hooks as hook_module
                from wsp.harness.service.requests import BadRequest

                rows = []
                for text_index, text in enumerate(request["texts"]):
                    offsets = [(0, 0)] * 2 + [(i, i + 1) for i in range(len(text))]  # one token per character
                    rows += [
                        (text_index, p)
                        for p in hook_module.resolve_positions(request["positions"], text, offsets, text_index)
                    ]
                np.save(os.path.join(out_dir, "rows.npy"), np.array(rows, np.int32))
                files["rows"] = [len(rows), 2]
                for index, hook in enumerate(request["hooks"]):
                    if "values_file" in hook:
                        width = np.load(hook["values_file"]).shape[-1]
                        if width != self.D_MODEL:
                            raise BadRequest(
                                f"hook {index}: the values have width {width}, the point has {self.D_MODEL}"
                            )
                    entry = {"i": index, "point": hook["point"], "action": hook["action"]}
                    if hook["action"] == "capture":
                        np.save(
                            os.path.join(out_dir, f"hook_{index}.npy"),
                            rng.normal(size=(len(rows), self.D_MODEL)).astype(np.float32),
                        )
                        entry["file"] = f"hook_{index}.npy"
                        files[f"hook_{index}"] = [len(rows), self.D_MODEL]
                    hook_summary.append(entry)
            return {
                "ok": True,
                "type": "teacher_forced",
                **({"hooks": hook_summary, "rows": len(rows)} if request.get("hooks") else {}),
                "lengths": lens,
                "files": files,
                "edited_tensors": n_edit if request["model"] == "edited" else 0,
                "mean_token_logprob": [
                    float(round(-3 + 0.01 * n_edit * (request["model"] == "edited") + rng.normal() * 0.1, 4))
                    for _ in lens
                ],
            }
        if request["type"] == "score":
            n_problems = len(request["problems"])

            def scored(shift):
                return {"problems": n_problems, "mean_answer_logprob": round(-2.0 + shift, 4), "all_digits_top1": 0.4}

            if request["model"] != "both":
                return {
                    "ok": True,
                    "type": "score",
                    "model": request["model"],
                    **scored(0.01 * n_edit * (request["model"] == "edited")),
                }
            return {
                "ok": True,
                "type": "score",
                "model": "both",
                "original": scored(0.0),
                "edited": scored(0.01 * n_edit),
                "paired_score": {
                    "items": n_problems,
                    "answer_logprob_difference": round(0.01 * n_edit, 4),
                    "logprob_standard_error": round(1.0 / np.sqrt(n_problems), 4),
                },
            }
        total = len(request["problems"]) * request["n"]
        base_acc = 0.40 + 0.01 * (seed % 7)

        def one(accuracy):
            return {
                "generations": total,
                "accuracy": round(accuracy, 4),
                "mean_tokens": 800,
                "cut_share": 0.05,
                "failures": {
                    "wrong_answer": int(total * (1 - accuracy) * 0.6),
                    "no_answer_finished": int(total * (1 - accuracy) * 0.4),
                    "cut_at_max_tokens": int(total * 0.05),
                },
            }

        if request["model"] == "both":
            gain = 0.002 * n_edit
            return {
                "ok": True,
                "type": "generate",
                "model": "both",
                "original": one(base_acc),
                "edited": one(base_acc + gain),
                "paired": {
                    "items": len(request["problems"]),
                    "accuracy_difference": round(gain, 4),
                    "standard_error": round(0.5 / np.sqrt(total), 4),
                },
            }
        return {
            "ok": True,
            "type": "generate",
            "model": request["model"],
            **one(base_acc + (0.002 * n_edit if request["model"] == "edited" else 0)),
        }


def make_scope_artifacts(root, layers=(1, 2), width=32, d_model=16, reference=True):
    """Write a tiny artifact folder (an SAE and a skip-transcoder per layer, random weights) with a real manifest."""
    import torch
    from safetensors.torch import save_file

    from wsp.harness.interp.artifacts import sha256_file

    os.makedirs(root, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    entries = []
    for kind in ("sae", "transcoder"):
        for layer in layers:
            directory = f"{kind}_layer_{layer}"
            os.makedirs(os.path.join(root, directory), exist_ok=True)
            tensors = {
                "w_enc": torch.randn(d_model, width, generator=generator) * 0.3,
                "w_dec": torch.randn(width, d_model, generator=generator) * 0.3,
                "b_enc": torch.randn(width, generator=generator) * 0.1,
                "b_dec": torch.randn(d_model, generator=generator) * 0.1,
                "threshold": torch.full((width,), 0.05),
            }
            if kind == "transcoder":
                tensors["affine_skip_connection"] = torch.randn(d_model, d_model, generator=generator) * 0.1
            save_file(tensors, os.path.join(root, directory, "params.safetensors"))
            hook_in = (
                f"model.layers.{layer}.output"
                if kind == "sae"
                else f"model.layers.{layer}.pre_feedforward_layernorm.output"
            )
            hook_out = (
                f"model.layers.{layer}.output"
                if kind == "sae"
                else f"model.layers.{layer}.post_feedforward_layernorm.output"
            )
            json.dump({"width": width, "model_name": "fake"}, open(os.path.join(root, directory, "config.json"), "w"))
            entries.append(
                {
                    "kind": kind,
                    "layer": layer,
                    "width": width,
                    "l0": "medium",
                    "skip": kind == "transcoder",
                    "hook_in": hook_in,
                    "hook_out": hook_out,
                    "directory": directory,
                    "sha256": {
                        name: sha256_file(os.path.join(root, directory, name))
                        for name in ("params.safetensors", "config.json")
                    },
                    **(
                        {"reference": {"explained_variance": 0.9, "relative_error": 0.2, "mean_active_features": 5.0}}
                        if reference
                        else {}
                    ),
                }
            )
    json.dump(
        {"model_id": "fake/model", "source_revision": "abc", "entries": entries},
        open(os.path.join(root, "manifest.json"), "w"),
    )
    return root
