"""The real forward-pass service (HF in-process on the GPU); same `run(request, store, out_dir, call_index)` shape as
the fake.

- Two models on the GPU: the original and an edit copy kept in sync with the EditStore (changed tensors copied in,
  reverted ones restored).
- One tokenization convention for every channel, `add_special_tokens=True`: a text starting with the literal "<bos>"
  gets two (as vLLM does with the authors' string prompts), others get one.
- generate: greedy on the dev items' fixed prefill prompts (`wsp.synth.score.render`), graded by `score.grade`; `both`
  reports the paired difference. Fixed batch layout, so a repeated request gives identical answers.
- teacher_forced: free texts; token log-probs, top-k, hidden states and MLP activations, with caps on tokens and bytes.
Attention probabilities and activations on generation are refused for free."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from wsp.harness.service.requests import BadRequest

from typing import TYPE_CHECKING
from collections.abc import Callable
from typing import Any
from wsp.types import Item, Json

if TYPE_CHECKING:
    from wsp.harness.state.edits import EditView

MAX_TOTAL_TOKENS = 524_288
MAX_RETURN_BYTES = 3_000_000_000


class HFService:
    """Runs forward passes on the original and an edited copy of the model, in the parent process."""

    def __init__(
        self,
        items: list[Item],
        *,
        device: str = "cuda",
        batch_size: int = 32,
        tf_batch_tokens: int = 4096,
        mode: str = "prefill",
        model_dir: str | None = None,
        log: Callable[..., None] = print,
    ) -> None:
        import torch
        from wsp import model as wsp_model

        self.torch, self.M, self.mode, self.device = torch, wsp_model, mode, device
        self.bs, self.tf_batch_tokens = batch_size, tf_batch_tokens
        self.tok = wsp_model.load_tokenizer()
        self.orig = wsp_model.load_model(device, model_dir=model_dir)
        self.edit = wsp_model.load_model(device, model_dir=model_dir)
        self.items = {i["id"]: i for i in items}
        self._applied: dict[str, str] = {}  # name -> state-hash of the copy currently in self.edit
        log(f"HFService ready: {len(self.items)} practice items on {device}")

    # ---- activations for the interpretation tools
    def capture(
        self, which: str, texts: list[str], layers: list[int], sites: list[str], store: EditView
    ) -> tuple[list[list[int]], dict[tuple[str, int], list[Any]]]:
        """Token ids of each text and its activations at the given sites and layers (original or edited copy)."""
        from wsp.harness.interp.capture import capture_activations

        token_ids = self._tokenize(texts)
        if which == "edited":
            self.sync(store)
        return token_ids, capture_activations(self._model(which), token_ids, layers, sites, self.device)

    def unembedding(self) -> Any:
        """The (tied) token embedding matrix [vocab, 640] as float32, used to read a direction as a token preference."""
        return self.orig.model.embed_tokens.weight.detach().float()

    def decode_tokens(self, token_ids: list[int]) -> list[str]:
        """The text of each token id."""
        return [self.tok.decode([token_id]) for token_id in token_ids]

    # ---- keeping the edit copy in sync with the agent's edits
    def sync(self, store: EditView) -> None:
        """Load the store's current edits into the edited copy."""
        torch = self.torch
        params, base = dict(self.edit.named_parameters()), dict(self.orig.named_parameters())
        want = set(store.edited())
        with torch.no_grad():
            for name in list(self._applied):
                if name not in want:
                    params[name].copy_(base[name])
                    del self._applied[name]
            for name in want:
                tag = hashlib.blake2b(
                    np.ascontiguousarray(store.edits[name]).tobytes(), digest_size=16
                ).hexdigest()  # by content: ids can be reused
                if self._applied.get(name) != tag:
                    params[name].copy_(
                        torch.from_numpy(store.edits[name]).to(params[name].dtype).to(params[name].device)
                    )
                    self._applied[name] = tag

    def _model(self, which: str) -> Any:
        return self.orig if which == "original" else self.edit

    # ---- teacher-forced
    def _tokenize(self, texts: list[str]) -> list[list[int]]:
        return [self.tok(text, add_special_tokens=True)["input_ids"] for text in texts]

    def _teacher_forced(self, request: Json, store: EditView, out_dir: str) -> Json:
        torch, returns = self.torch, request["return"]
        token_ids = self._tokenize(request["texts"])
        total = sum(len(padded_ids) for padded_ids in token_ids)
        if total > MAX_TOTAL_TOKENS:
            raise BadRequest(f"{total} tokens in total exceeds the limit of {MAX_TOTAL_TOKENS}")
        if returns.get("attn_layers"):
            raise BadRequest("attention probabilities are not available in this build")
        max_length = max(len(padded_ids) for padded_ids in token_ids)
        n_texts = len(token_ids)
        estimated_bytes = 0
        estimated_bytes += 4 * n_texts * (max_length - 1) if returns.get("token_logprobs") else 0
        estimated_bytes += 8 * n_texts * (max_length - 1) * returns.get("topk", 0)
        estimated_bytes += 4 * n_texts * max_length * 640 * len(
            returns.get("hidden_states", [])
        ) + 4 * n_texts * max_length * 2048 * len(returns.get("mlp_act", []))
        if estimated_bytes > MAX_RETURN_BYTES:
            raise BadRequest(
                f"the requested outputs would be about {estimated_bytes / 1e9:.1f} GB; ask for fewer texts, layers or "
                "tokens"
            )
        model = self._model(request["model"])
        if request["model"] == "edited":
            self.sync(store)
        os.makedirs(out_dir, exist_ok=True)
        order = sorted(range(n_texts), key=lambda i: len(token_ids[i]))
        hs_layers, mlp_layers = returns.get("hidden_states", []), returns.get("mlp_act", [])
        lp_all = np.full((n_texts, max_length - 1), np.nan, np.float32) if returns.get("token_logprobs") else None
        topk = returns.get("topk")
        tk_i = np.full((n_texts, max_length - 1, topk), -1, np.int32) if topk else None
        tk_v = np.full((n_texts, max_length - 1, topk), np.nan, np.float32) if topk else None
        hidden_buffers = {layer: np.zeros((n_texts, max_length, 640), np.float32) for layer in hs_layers}
        mlp_acts = {layer: np.zeros((n_texts, max_length, 2048), np.float32) for layer in mlp_layers}
        hooks: list[Any] = []
        captured: dict[int, Any] = {}
        for layer in mlp_layers:
            hooks.append(
                model.model.layers[layer].mlp.down_proj.register_forward_hook(
                    lambda module, inputs, output, layer=layer: captured.__setitem__(layer, inputs[0].detach())
                )
            )
        means = [0.0] * n_texts
        try:
            cursor = 0
            while cursor < n_texts:
                batch: list[int] = []
                longest = 0
                while (
                    cursor < n_texts
                ):  # texts are sorted by length: take at least one, stop when the token budget would be exceeded
                    cand = max(longest, len(token_ids[order[cursor]]))
                    if batch and (len(batch) + 1) * cand > self.tf_batch_tokens:
                        break
                    batch.append(order[cursor])
                    longest = cand
                    cursor += 1
                longest_length = longest
                pad_id = self.tok.pad_token_id or 0
                padded_ids = torch.tensor(
                    [token_ids[i] + [pad_id] * (longest_length - len(token_ids[i])) for i in batch], device=self.device
                )
                mask = torch.tensor(
                    [[1] * len(token_ids[i]) + [0] * (longest_length - len(token_ids[i])) for i in batch],
                    device=self.device,
                )
                with torch.inference_mode():
                    output = model(input_ids=padded_ids, attention_mask=mask, output_hidden_states=bool(hs_layers))
                for row, i in enumerate(batch):
                    length = len(token_ids[i])
                    log_probs = torch.log_softmax(output.logits[row, : length - 1].float(), -1)
                    targets = padded_ids[row, 1:length]
                    token_logprobs = log_probs.gather(1, targets[:, None])[:, 0]
                    means[i] = float(token_logprobs.mean()) if length > 1 else 0.0
                    if lp_all is not None:
                        lp_all[i, : length - 1] = token_logprobs.cpu().numpy()
                    if topk:
                        topk_values, topk_indices = log_probs.topk(topk, -1)
                        tk_v[i, : length - 1], tk_i[i, : length - 1] = (  # type: ignore[index]  # set whenever topk is
                            topk_values.cpu().numpy(),
                            topk_indices.cpu().numpy().astype(np.int32),
                        )
                    for layer in hs_layers:
                        hidden_buffers[layer][i, :length] = (
                            output.hidden_states[layer][row, :length].float().cpu().numpy()
                        )
                    for layer in mlp_layers:
                        mlp_acts[layer][i, :length] = captured[layer][row, :length].float().cpu().numpy()
        finally:
            for hook in hooks:
                hook.remove()
        files = {}

        def save(name: str, array: np.ndarray) -> None:
            np.save(os.path.join(out_dir, name + ".npy"), array)
            files[name] = list(array.shape)

        save(
            "input_ids",
            np.array([padded_ids + [-1] * (max_length - len(padded_ids)) for padded_ids in token_ids], np.int32),
        )
        if lp_all is not None:
            save("token_logprobs", lp_all)
        if topk:
            save("topk_ids", tk_i)  # type: ignore[arg-type]  # set whenever topk is
            save("topk_logprobs", tk_v)  # type: ignore[arg-type]
        for layer in hs_layers:
            save(f"hidden_{layer}", hidden_buffers[layer])
        for layer in mlp_layers:
            save(f"mlp_act_{layer}", mlp_acts[layer])
        return {
            "ok": True,
            "type": "teacher_forced",
            "model": request["model"],
            "lengths": [len(padded_ids) for padded_ids in token_ids],
            "files": files,
            "edited_tensors": len(store.edited()) if request["model"] == "edited" else 0,
            "mean_token_logprob": [round(mean_value, 5) for mean_value in means],
        }

    # ---- generation (greedy, fixed prompts)
    def _generate_one(self, which: str, items: list[Item], max_tokens: int) -> list[Json]:
        from dataclasses import replace
        from wsp import generate as wsp_generate
        from wsp.synth import score as synth_score

        prompts = [synth_score.render(self.tok, item, self.mode) for item in items]
        recs, _ = wsp_generate.generate_hf(
            self._model(which),
            self.tok,
            prompts,
            1,
            replace(wsp_generate.GEMMA3, temperature=0.0, max_tokens=max_tokens),
            batch_size=self.bs,
            add_special_tokens=True,
            log=lambda *_: None,
        )
        rows = []
        for record in recs:
            item = items[record["prompt_idx"]]
            rows.append(
                {
                    "id": item["id"],
                    "response": record["text"],
                    "correct": synth_score.grade(item, record["text"], self.mode)["exact_strict"],
                    "n_tokens": record["n_tokens"],
                    "finish_reason": record["finish_reason"],
                }
            )
        return rows

    @staticmethod
    def _summ(rows: list[Json]) -> Json:
        n_rows = len(rows)
        wrong = [row for row in rows if not row["correct"] and row["finish_reason"] == "stop"]
        import re

        no_ans = sum(1 for row in wrong if re.match(r"\s*\d", row["response"]) is None)
        return {
            "generations": n_rows,
            "accuracy": round(sum(row["correct"] for row in rows) / n_rows, 4),
            "mean_tokens": round(sum(row["n_tokens"] for row in rows) / n_rows, 1),
            "cut_share": round(sum(row["finish_reason"] == "length" for row in rows) / n_rows, 4),
            "failures": {
                "wrong_answer": len(wrong) - no_ans,
                "no_answer_finished": no_ans,
                "cut_at_max_tokens": sum(row["finish_reason"] == "length" for row in rows),
            },
        }

    def _generate(self, request: Json, store: EditView, out_dir: str) -> Json:
        if request.get("activations"):
            raise BadRequest(
                "activations on generation passes are not available; use a teacher_forced pass on the prompt and the "
                "answer"
            )
        if request["n"] != 1:
            raise BadRequest(
                "decoding is greedy, so n must be 1 (the same request on the same weights gives the same answers)"
            )
        items = [self.items[problem_id] for problem_id in request["problems"]]
        os.makedirs(out_dir, exist_ok=True)
        if request["model"] in ("edited", "both"):
            self.sync(store)
        summaries = {}
        for which in ["original", "edited"] if request["model"] == "both" else [request["model"]]:
            rows = self._generate_one(which, items, request["max_tokens"])
            summaries[which] = rows
            with open(os.path.join(out_dir, f"gen_{which}.jsonl"), "w") as file:
                for row in rows:
                    file.write(json.dumps(row) + "\n")
        if request["model"] != "both":
            return {
                "ok": True,
                "type": "generate",
                "model": request["model"],
                **self._summ(summaries[request["model"]]),
            }
        original_correct, edited_correct = (
            np.array([row["correct"] for row in summaries["original"]], float),
            np.array([row["correct"] for row in summaries["edited"]], float),
        )
        differences = edited_correct - original_correct
        return {
            "ok": True,
            "type": "generate",
            "model": "both",
            "original": self._summ(summaries["original"]),
            "edited": self._summ(summaries["edited"]),
            "paired": {
                "items": len(differences),
                "accuracy_difference": round(float(differences.mean()), 4),
                "standard_error": round(float(differences.std(ddof=1) / np.sqrt(len(differences))), 4)
                if len(differences) > 1
                else None,
                "samples_wrong_to_right": int((differences > 0).sum()),
                "samples_right_to_wrong": int((differences < 0).sum()),
            },
        }

    def run(self, request: Json, store: EditView, out_dir: str, call_index: int) -> Json:
        """Execute one forward-pass request; writes its result under `out_dir` as call `call_index`."""
        return (
            self._generate(request, store, out_dir)
            if request["type"] == "generate"
            else self._teacher_forced(request, store, out_dir)
        )
