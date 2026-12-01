"""Scoring for the synthetic arithmetic suite: two independent channels.

gen: greedy exact match (HF or vLLM). tf: teacher-forced log-probs of the correct answer digits (HF only).

    python -m wsp.synth.score gen --backend {hf,vllm} --items items.jsonl --out DIR [--mode prefill] [--max-tokens 48]
    python -m wsp.synth.score tf  --items items.jsonl --out DIR [--mode prefill] [--batch-size 16] [--single-bos]

Prompt modes:
  prefill (default)  the reply is prefilled with "x op y = " and the model supplies the digits, so the score measures
                     arithmetic rather than reply format (plain "answer with just the number" gets 0.3% exact).
  natural            the MATH-500 prompt with nothing prefilled; generation only; lenient = last integer.
  instruction        "Answer with just the number."; the model rarely follows it, so it is not used for reported scores.
Digits are single tokens and the prefill ends in a lone space token, so answer digit k is predicted at position
len(prompt) - 1 + k. `double_bos=True` (default) feeds [bos, bos, ...] as vLLM does with the authors' string prompts.
Exact match: strict = the first number of the reply, lenient = the last integer. Teacher-forced record per item:
digit_logprobs, answer_logprob, top1_digits, tf_exact, and each digit's place and carry-in."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from dataclasses import replace

from wsp.synth.gen import OPSYM

from collections.abc import Callable
from typing import Any
from wsp.types import Item, Json

INSTRUCTION = "Answer with just the number."
MAX_NEW_TOKENS = 48
MODES = ("prefill", "instruction", "natural")
NATURAL_MAX_TOKENS = 512


def user_message(item: Item) -> str:
    """User turn of the instruction mode."""
    return item["question"] + "\n" + INSTRUCTION


def equation_prefix(item: Item) -> str:
    """The prefilled start of the reply in prefill mode: "x op y = " with the operands in the displayed order."""
    shown_first, shown_second = (item["b"], item["a"]) if item.get("flipped") else (item["a"], item["b"])
    return f"{shown_first} {OPSYM[item['op']]} {shown_second} = "


def _natural_instruction() -> str:
    from wsp.grading import mathqa

    return mathqa.INSTRUCTION


def render(tokenizer: Any, item: Item, mode: str = "prefill") -> str:
    """The chat-template STRING for an item (it starts with <bos>; see double_bos). Prefill mode ends with the prefilled
    equation, so generation continues from the answer.

    Args:
        tokenizer: the model's tokenizer.
        item: problem record.
        mode: scoring mode (prefill, instruction or natural).
    """
    if mode == "instruction":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message(item)}], tokenize=False, add_generation_prompt=True
        )
    if mode == "natural":
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": item["question"] + "\n" + _natural_instruction()}],
            tokenize=False,
            add_generation_prompt=True,
        )
    if mode != "prefill":
        raise ValueError(mode)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": item["question"]}], tokenize=False, add_generation_prompt=True
    ) + equation_prefix(item)


# ---- exact match ----


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (brace matched), or None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j : k - 1] if depth == 0 else None


def grade(item: Item, text: str, mode: str = "prefill") -> Json:
    """Grade completion `text` for `item` under scoring `mode`."""
    ints = re.findall(r"\d[\d,]*", text)
    lenient = bool(ints) and ints[-1].replace(",", "") == item["answer"]
    if mode == "natural":
        boxed = last_boxed(text)
        norm = None if boxed is None else re.sub(r"[\s$,]|\\[,!;]", "", boxed)
        strict = norm == item["answer"]
    elif mode == "prefill":
        number_match = re.match(r"\s*(\d[\d,]*)", text)  # the first number of the reply
        strict = number_match is not None and number_match.group(1).replace(",", "") == item["answer"]
    else:
        stripped = text.strip()
        body = stripped[:-1].strip() if stripped.endswith(".") else stripped
        strict = re.fullmatch(r"\d[\d,]*", body) is not None and body.replace(",", "") == item["answer"]
    return {"exact_strict": int(strict), "exact_lenient": int(lenient)}


# ---- per-digit carry flags (add/sub) ----


def digit_flags(operation: str, operand_a: int, operand_b: int) -> list[tuple[int, int | None]]:
    """Per answer digit, most significant first: (place from the ones digit, carry_in). carry_in is 1 when a carry (add)
    or
    borrow (sub) arrives at that place; for the leading carry-out digit of an addition it is 1; None for
    multiplication."""
    n_digits = len(
        str(
            operand_a + operand_b
            if operation == "add"
            else operand_a - operand_b
            if operation == "sub"
            else operand_a * operand_b
        )
    )
    flags, carry = [], 0
    for i in range(n_digits):
        digit_a, digit_b = (operand_a // 10**i) % 10, (operand_b // 10**i) % 10
        flags.append((i, carry if operation in ("add", "sub") else None))
        if operation == "add":
            carry = (digit_a + digit_b + carry) // 10
        elif operation == "sub":
            carry = 1 if digit_a - digit_b - carry < 0 else 0
    return flags[::-1]


# ---- teacher-forced log-probabilities ----


def teacher_forced(
    model: Any,
    tokenizer: Any,
    items: list[Item],
    batch_size: int = 16,
    double_bos: bool = True,
    mode: str = "prefill",
    log: Callable[..., None] = print,
) -> list[Json]:
    """Log-prob of each correct answer digit given the prompt and the correct digits before it (in instruction mode also
    the end-of-turn token after the digits).
    `model(input_ids=, attention_mask=)` must return an object with `.logits` [B, T, V]. batch_size is small because the
    logits are [B, T, 262144] in bf16. Returns records in the order of `items`.

    Args:
        model: HF causal LM.
        tokenizer: its tokenizer.
        items: problems to score.
        batch_size: items per forward pass.
        double_bos: prepend a second <bos>, as the authors' vLLM runs do.
        mode: scoring mode (not natural).
        log: progress printer.
    """
    import torch

    if mode == "natural":
        raise ValueError("natural mode is generation only (free-form reasoning has no digit sequence to teacher-force)")
    digit_ids = tokenizer.convert_tokens_to_ids(list("0123456789"))
    end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    seqs = []
    for item in items:
        prompt_ids = tokenizer(render(tokenizer, item, mode), add_special_tokens=double_bos)["input_ids"]
        seqs.append(
            (
                prompt_ids,
                [digit_ids[int(answer_char)] for answer_char in item["answer"]]
                + ([end_of_turn_id] if mode == "instruction" else []),
            )
        )
    order = sorted(range(len(items)), key=lambda i: len(seqs[i][0]) + len(seqs[i][1]))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    results: list[Any] = [None] * len(items)
    start_time = time.time()
    device = getattr(model, "device", "cpu")
    for start in range(0, len(order), batch_size):
        batch_indices = order[start : start + batch_size]
        rows = [seqs[i][0] + seqs[i][1] for i in batch_indices]
        max_length = max(map(len, rows))
        padded_ids = torch.tensor(
            [sequence + [pad_id] * (max_length - len(sequence)) for sequence in rows], device=device
        )
        mask = torch.tensor(
            [[1] * len(sequence) + [0] * (max_length - len(sequence)) for sequence in rows], device=device
        )
        with torch.inference_mode():
            logits = model(input_ids=padded_ids, attention_mask=mask).logits
        for row, i in enumerate(batch_indices):
            prompt_ids, target_ids = seqs[i]
            positions = torch.arange(len(prompt_ids) - 1, len(prompt_ids) - 1 + len(target_ids), device=logits.device)
            selected_logits = logits[
                row, positions
            ].float()  # [len(tgt), V]: the rows that predict digits and end-of-turn
            log_probs = torch.log_softmax(selected_logits, dim=-1)
            target_tensor = torch.tensor(target_ids, device=logits.device)
            target_logprobs = log_probs[torch.arange(len(target_ids), device=logits.device), target_tensor].tolist()
            top1 = (selected_logits.argmax(-1) == target_tensor).tolist()
            item = items[i]
            flags = digit_flags(item["op"], item["a"], item["b"])
            n_answer_digits = len(item["answer"])
            results[i] = {
                "id": item["id"],
                "digit_logprobs": target_logprobs[:n_answer_digits],
                "eot_logprob": target_logprobs[n_answer_digits] if len(target_logprobs) > n_answer_digits else None,
                "answer_logprob": sum(target_logprobs[:n_answer_digits]),
                "top1_digits": top1[:n_answer_digits],
                "top1_eot": top1[n_answer_digits] if len(top1) > n_answer_digits else None,
                "tf_exact": all(top1),
                "places": [flag[0] for flag in flags],
                "carry_in": [flag[1] for flag in flags],
            }
        log(f"tf {min(start + batch_size, len(order))}/{len(order)} ({time.time() - start_time:.0f}s)")
    return results


# ---- analysis helpers (pandas imported lazily) ----


def frame(
    items: list[Item], generation_records: list[Json] | None = None, teacher_forced_records: list[Json] | None = None
) -> Any:
    """Item metadata joined with gen / tf records (each a list of dicts keyed by id) into a DataFrame.

    Args:
        items: problem records.
        generation_records: generation results keyed by id.
        teacher_forced_records: teacher-forced results keyed by id.
    """
    import pandas as pd

    df = pd.DataFrame(items).set_index("id")
    if generation_records:
        df = df.join(
            pd.DataFrame(generation_records).set_index("id")[
                ["response", "n_tokens", "finish_reason", "exact_strict", "exact_lenient"]
            ]
        )
    if teacher_forced_records:
        teacher_forced_table = pd.DataFrame(teacher_forced_records).set_index("id")
        df = df.join(
            teacher_forced_table[
                ["answer_logprob", "eot_logprob", "tf_exact", "digit_logprobs", "places", "carry_in", "top1_digits"]
            ]
        )
    return df


def summarize(df: Any, group_columns: list[str]) -> Any:
    """Mean of each available score by the columns `by` (e.g. ['op', 'digits_a', 'carry_bin', 'format'])."""
    cols = [column for column in ("exact_strict", "exact_lenient", "tf_exact", "answer_logprob") if column in df]
    grouped = df.groupby(group_columns)
    return grouped[cols].mean().join(grouped.size().rename("n"))


# ---- CLI ----


def _read_items(path: str, only_format: str | None = None) -> list[Item]:
    """`path` is a jsonl file, or `VERSION:SPLIT` for a frozen split of the versioned data (checksum-verified), e.g.
    v1:dev."""
    if re.fullmatch(r"[\w.-]+:\w+", path):
        from wsp.synth import data

        version, split = path.split(":")
        items = data.load(version, split)
    else:
        items = [json.loads(line) for line in open(os.path.expanduser(path))]
    return [i for i in items if only_format in (None, i["format"])]


def _write(path: str, rows: list[Json]) -> None:
    with gzip.open(path, "wt") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    """Command line: score a samples file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["gen", "tf"])
    parser.add_argument("--items", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf", help="gen only")
    parser.add_argument("--mode", choices=MODES, default="prefill")
    parser.add_argument(
        "--max-tokens", type=int, default=None, help=f"default {MAX_NEW_TOKENS}; {NATURAL_MAX_TOKENS} in natural mode"
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--single-bos", action="store_true")
    parser.add_argument("--format", choices=["bare", "word"], help="score only items of this format")
    args = parser.parse_args()
    from wsp import model as wsp_model

    items = _read_items(args.items, args.format)
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    start_time = time.time()
    tokenizer = wsp_model.load_tokenizer()
    meta = {
        "cmd": args.cmd,
        "items_source": args.items,
        "format": args.format,
        "n_items": len(items),
        "mode": args.mode,
        "double_bos": not args.single_bos,
        "instruction": INSTRUCTION,
        "model": wsp_model.MODEL_ID,
        "revision": wsp_model.REVISION,
    }
    if args.cmd == "gen":
        from wsp import generate as wsp_generate

        prompts = [render(tokenizer, item, args.mode) for item in items]
        max_tokens = args.max_tokens or (NATURAL_MAX_TOKENS if args.mode == "natural" else MAX_NEW_TOKENS)
        sampling = replace(wsp_generate.GEMMA3, temperature=0.0, max_tokens=max_tokens)  # temperature 0 = greedy
        if args.backend == "hf":
            recs, _ = wsp_generate.generate_hf(
                wsp_model.load_model(),
                tokenizer,
                prompts,
                1,
                sampling,
                batch_size=64,
                add_special_tokens=not args.single_bos,
            )
        else:
            recs, _ = wsp_generate.generate_vllm(wsp_model.ensure_model(), prompts, 1, sampling)
        rows = [
            {
                "id": items[record["prompt_idx"]]["id"],
                "response": record["text"],
                "n_tokens": record["n_tokens"],
                "finish_reason": record["finish_reason"],
                **grade(items[record["prompt_idx"]], record["text"], args.mode),
            }
            for record in recs
        ]
        _write(os.path.join(out_dir, "gen.jsonl.gz"), rows)
        meta.update(
            backend=args.backend,
            max_tokens=max_tokens,
            cut_share=sum(record["finish_reason"] == "length" for record in rows) / len(rows),
            exact_strict=sum(record["exact_strict"] for record in rows) / len(rows),
            exact_lenient=sum(record["exact_lenient"] for record in rows) / len(rows),
        )
    else:
        rows = teacher_forced(wsp_model.load_model(), tokenizer, items, args.batch_size, not args.single_bos, args.mode)
        _write(os.path.join(out_dir, "tf.jsonl.gz"), rows)
        meta.update(
            backend="hf",
            mean_answer_logprob=sum(record["answer_logprob"] for record in rows) / len(rows),
            tf_exact=sum(record["tf_exact"] for record in rows) / len(rows),
        )
    meta["wall_s"] = round(time.time() - start_time, 1)
    json.dump(meta, open(os.path.join(out_dir, f"{args.cmd}_run.json"), "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
