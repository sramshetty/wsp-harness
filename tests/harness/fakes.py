"""Test doubles for the harness (not part of the shipped package)."""

import hashlib
import json
import os

import numpy as np


class FakeService:
    """Deterministic stand-in with the real service's call shape: summaries depend on the request and the edit state,
    files are written to out_dir."""

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = []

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
            return {
                "ok": True,
                "type": "teacher_forced",
                "lengths": lens,
                "files": files,
                "edited_tensors": n_edit if request["model"] == "edited" else 0,
                "mean_token_logprob": [
                    float(round(-3 + 0.01 * n_edit * (request["model"] == "edited") + rng.normal() * 0.1, 4))
                    for _ in lens
                ],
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
