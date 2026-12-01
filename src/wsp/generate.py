"""Generate MATH-500 answers with either backend (HF in the main environment; vLLM in its own environment, with
`PYTHONPATH=src ~/venvs/wsp-vllm/bin/python -m wsp.generate ...`).

    python -m wsp.generate --backend {hf,vllm} --prompts prompts.jsonl --out DIR [--n 4] [--max-tokens 8192]

Writes to DIR: samples_raw.jsonl.gz (one row per sample), prompt_ids.jsonl (the prompt token ids as the backend used
them) and run.json (backend, versions, sampling, timing). finish_reason is 'stop' or 'length' as in vLLM; token_ids
include the stop token, `text` does not. Backends agree statistically, not bit for bit.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from dataclasses import asdict, dataclass

from collections.abc import Callable
from typing import Any
from wsp.types import Json


@dataclass(frozen=True)
class Sampling:
    """Sampling parameters (the authors' Gemma 3 settings by default)."""

    temperature: float = 1.0
    top_k: int = 64
    top_p: float = 0.95
    max_tokens: int = 8192
    seed: int = 0


GEMMA3 = Sampling()  # the authors' SAMPLING_GEMMA3


def generate_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    n_samples: int = 1,
    sampling: Sampling = GEMMA3,
    batch_size: int = 64,
    add_special_tokens: bool = True,
    on_batch: Callable[[list[Json]], None] | None = None,
    log: Callable[..., None] = print,
) -> tuple[list[Json], list[list[int]]]:
    """Sample `n_samples` completions of each prompt string with HF `generate`, using an already-loaded model.

    An in-memory edited model can be sampled without saving a checkpoint. Every (prompt, sample) pair is a row; rows are
    sorted by prompt length and each batch runs until all its rows stop or reach max_tokens.

    Args:
        model: a loaded HF causal LM.
        tokenizer: its tokenizer.
        prompts: fully templated prompt strings.
        n_samples: completions per prompt.
        sampling: temperature, top-p, max tokens and seed.
        batch_size: rows generated together.
        add_special_tokens: the chat-template string already starts with <bos>; True (default) adds a second one, giving
            [2, 2, ...] as vLLM 0.33.0 does with the authors' string prompt, so HF matches the reported vLLM runs.
        on_batch: called with the records after every batch, e.g. to append to disk so a crash loses little.
        log: progress printer.

    Returns:
        (records sorted by (prompt_idx, sample_idx), prompt token ids per prompt); a record is
        {prompt_idx, sample_idx, text, token_ids, n_tokens, finish_reason}"""
    import torch

    rows = sorted(
        ((i, k) for i in range(len(prompts)) for k in range(n_samples)), key=lambda sample: len(prompts[sample[0]])
    )
    pad_id = tokenizer.pad_token_id
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    tokenizer.padding_side = "left"
    samples, start_time = [], time.time()
    for batch_index, start in enumerate(range(0, len(rows), batch_size)):
        chunk = rows[start : start + batch_size]
        encoded = tokenizer(
            [prompts[i] for i, _ in chunk], return_tensors="pt", padding=True, add_special_tokens=add_special_tokens
        ).to(model.device)
        torch.manual_seed(sampling.seed * 1_000_003 + batch_index)
        with torch.inference_mode():
            # temperature 0 means greedy decoding (no sampling arguments); anything else samples
            generate_kwargs = (
                {"do_sample": False}
                if sampling.temperature == 0
                else {
                    "do_sample": True,
                    "temperature": sampling.temperature,
                    "top_k": sampling.top_k,
                    "top_p": sampling.top_p,
                }
            )
            generated = model.generate(
                **encoded, **generate_kwargs, max_new_tokens=sampling.max_tokens, pad_token_id=pad_id
            )
        generated = generated[:, encoded["input_ids"].shape[1] :].tolist()
        recs = []
        for (i, k), toks in zip(chunk, generated):
            stop = next((j for j, token in enumerate(toks) if token in eos_ids), None)
            token_ids = toks if stop is None else toks[: stop + 1]
            recs.append(
                {
                    "prompt_idx": i,
                    "sample_idx": k,
                    "text": tokenizer.decode(token_ids if stop is None else token_ids[:-1], skip_special_tokens=True),
                    "token_ids": token_ids,
                    "n_tokens": len(token_ids),
                    "finish_reason": "length" if stop is None else "stop",
                }
            )
        samples += recs
        if on_batch:
            on_batch(recs)
        elapsed = time.time() - start_time
        log(
            f"batch {batch_index + 1}/{-(-len(rows) // batch_size)}: {len(samples)}/{len(rows)} samples, "
            f"{elapsed:.0f}s, "
            f"{sum(sample['n_tokens'] for sample in samples) / elapsed:.0f} tok/s"
        )
    pids = [tokenizer(prompt, add_special_tokens=add_special_tokens)["input_ids"] for prompt in prompts]
    return sorted(samples, key=lambda sample: (sample["prompt_idx"], sample["sample_idx"])), pids


def generate_vllm(
    model_path: str,
    prompts: list[str],
    n_samples: int = 1,
    sampling: Sampling = GEMMA3,
    gpu_mem: float = 0.85,
    log: Callable[..., None] = print,
) -> tuple[list[Json], list[list[int]]]:
    """Sample with vLLM, the authors' backend and call shape: string prompts, SamplingParams(n=n, seed=...),
    LLM(dtype=bfloat16, max_model_len=max_tokens+2048, seed=0). Same return value as generate_hf.

    Args:
        model_path: local model directory.
        prompts: fully templated prompt strings.
        n_samples: completions per prompt.
        sampling: temperature, top-p, max tokens and seed.
        gpu_mem: fraction of GPU memory vLLM may use.
        log: progress printer.
    """
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=sampling.max_tokens + 2048,
        seed=0,
    )
    sampling_params = SamplingParams(
        n=n_samples,
        temperature=sampling.temperature,
        top_k=sampling.top_k,
        top_p=sampling.top_p,
        max_tokens=sampling.max_tokens,
        seed=sampling.seed,
    )
    outs = llm.generate(prompts, sampling_params)
    n_unexpected_finish = sum(
        1
        for request_output in outs
        for completion in request_output.outputs
        if completion.finish_reason not in ("stop", "length")
    )
    if n_unexpected_finish:  # an engine stopped from outside returns partial answers (the authors hit this too)
        raise RuntimeError(f"{n_unexpected_finish} generations ended without finishing or reaching max_tokens")
    recs = [
        {
            "prompt_idx": i,
            "sample_idx": k,
            "text": completion_output.text,
            "token_ids": list(completion_output.token_ids),
            "n_tokens": len(completion_output.token_ids),
            "finish_reason": completion_output.finish_reason,
        }
        for i, request_output in enumerate(outs)
        for k, completion_output in enumerate(request_output.outputs)
    ]
    return recs, [list(request_output.prompt_token_ids) for request_output in outs]


def _versions(backend: str) -> dict[str, str]:
    import importlib.metadata as importlib_metadata

    names = ["torch", "transformers"] + (["vllm"] if backend == "vllm" else [])
    return {k: importlib_metadata.version(k) for k in names}


def main() -> None:
    """Command line: generate samples."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["hf", "vllm"], required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=GEMMA3.max_tokens)
    parser.add_argument("--batch-size", type=int, default=64, help="hf only")
    parser.add_argument("--gpu-mem", type=float, default=0.85, help="vllm only: gpu_memory_utilization")
    parser.add_argument("--single-bos", action="store_true", help="hf only: tokenize without the second <bos>")
    args = parser.parse_args()
    from dataclasses import replace
    from wsp import model as wsp_model

    sampling = replace(GEMMA3, max_tokens=args.max_tokens)
    rows = [json.loads(line) for line in open(os.path.expanduser(args.prompts))]
    prompts = [record["prompt"] for record in rows]
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    sink = gzip.open(os.path.join(out_dir, "samples_raw.jsonl.gz"), "wt")

    def write(recs: list[Json]) -> None:
        for record in recs:
            record = dict(record)
            record = {"id": rows[record.pop("prompt_idx")]["id"], **record}
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        sink.flush()

    start_time = time.time()
    if args.backend == "hf":
        recs, pids = generate_hf(
            wsp_model.load_model(),
            wsp_model.load_tokenizer(),
            prompts,
            args.n,
            sampling,
            args.batch_size,
            not args.single_bos,
            on_batch=write,
        )
    else:
        recs, pids = generate_vllm(wsp_model.ensure_model(), prompts, args.n, sampling, args.gpu_mem)
        write(recs)
    sink.close()
    wall = time.time() - start_time
    with open(os.path.join(out_dir, "prompt_ids.jsonl"), "w") as file:
        for record, ids in zip(rows, pids):
            file.write(json.dumps({"id": record["id"], "token_ids": ids}) + "\n")
    tokens = sum(record["n_tokens"] for record in recs)
    json.dump(
        {
            "backend": args.backend,
            "model": wsp_model.MODEL_ID,
            "revision": wsp_model.REVISION,
            "sampling": asdict(sampling),
            "n": args.n,
            "n_prompts": len(rows),
            "add_special_tokens": None if args.backend == "vllm" else not args.single_bos,
            "versions": _versions(args.backend),
            "wall_s": round(wall, 1),
            "total_tokens": tokens,
            "tok_per_s": round(tokens / wall, 1),
            "env": {k: os.environ.get(k) for k in ("VLLM_USE_FLASHINFER_SAMPLER",)},
        },
        open(os.path.join(out_dir, "run.json"), "w"),
        indent=1,
    )
    print(f"{len(recs)} samples, {tokens} tokens, {wall:.0f}s, {tokens / wall:.0f} tok/s -> {out_dir}")


if __name__ == "__main__":
    main()
