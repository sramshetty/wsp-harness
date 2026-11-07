"""The agent's data package (`/data` in the kernel): a stratified subset of the frozen dev split, nothing else.

    dev.jsonl               id, question, answer, op, format, digits_a, digits_b, carries
    eval_prompt_format.txt  the exact evaluation prompt for one item, so the agent can build probe texts
    README.txt, manifest.json

`verify_package` is the data firewall check: no problem in the package occurs in the held-out or any transfer split,
and the directory holds only the listed files."""

from __future__ import annotations

import json
import os
import random

from wsp.synth import data as synth_data
from wsp.synth import gen as synth_gen

from typing import Any
from wsp.types import Item, Json

FILES = {"dev.jsonl", "eval_prompt_format.txt", "README.txt", "manifest.json"}
FIELDS = ("id", "question", "answer", "op", "format", "digits_a", "digits_b", "carries")
README = """Practice problems for the arithmetic task (the dev split of a frozen, checksummed data version).
dev.jsonl: one JSON object per line: id, question (the text the model is asked), answer (the reference integer),
op (add|sub|mul), format (bare|word), digits_a, digits_b (operand digit counts),
carries (carries for add, borrows for sub, total carry value for mul).
Use these ids as `problems` in generate requests.
eval_prompt_format.txt shows the exact evaluation prompt for one problem.
"""


def stratified(items: list[Item], n_items: int | None, seed: int = 0, informative_share: float = 0.85) -> list[Item]:
    """Every item when `n_items` is None or covers them; else about n: equal quota per informative cell, a small quota
    in the guard cells, filled up at random.

    Args:
        items: candidate problems.
        n_items: target size, or None for every item.
        seed: shuffling seed.
        informative_share: fraction of the quota for informative cells.
    """
    if n_items is None or n_items >= len(items):
        return sorted(items, key=lambda item: item["id"])
    cell_class = synth_gen.cell_classes()
    rng = random.Random(f"datapkg|{seed}")
    items_by_cell: dict[str, list[Item]] = {}
    for item in items:
        items_by_cell.setdefault(item["cell"], []).append(item)
    informative_cells = sorted(cell for cell in items_by_cell if cell_class[cell] == "informative")
    guard = sorted(cell for cell in items_by_cell if cell_class[cell] != "informative")
    q_inf = max(1, int(n_items * informative_share) // max(len(informative_cells), 1))
    q_guard = max(1, (n_items - q_inf * len(informative_cells)) // max(len(guard), 1)) if guard else 0
    chosen = []
    for cell in informative_cells + guard:
        pool = list(items_by_cell[cell])
        rng.shuffle(pool)
        chosen += pool[: (q_inf if cell in informative_cells else q_guard)]
    rest = [item for item in items if item not in chosen]
    rng.shuffle(rest)
    chosen += rest[: max(0, n_items - len(chosen))]
    return sorted(chosen[:n_items], key=lambda item: item["id"])


def build(
    out_dir: str, *, version: str = "v1", n_problems: int | None = 200, seed: int = 0, tokenizer: Any = None
) -> Json:
    """Write the agent's data package (the problems it may see) to `out_dir`.

    Args:
        out_dir: where the package is written.
        version: frozen data version.
        n_problems: number of dev problems to include, or None for all of them.
        seed: sampling seed.
        tokenizer: renders the example prompt when given.
    """
    items = stratified(synth_data.load(version, "dev"), n_problems, seed)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dev.jsonl"), "w") as file:
        for item in items:
            file.write(json.dumps({k: item[k] for k in FIELDS}, ensure_ascii=False) + "\n")
    example = items[0]
    if tokenizer is not None:
        from wsp.synth import score as synth_score

        prompt = synth_score.render(tokenizer, example, "prefill")
    else:
        prompt = f"<bos><start_of_turn>user\n{example['question']}<end_of_turn>\n<start_of_turn>model\n"
    open(os.path.join(out_dir, "eval_prompt_format.txt"), "w").write(
        "The model is evaluated with its chat template; the user turn is the question and the model's reply is "
        "prefilled with the equation, then it writes the answer.\n"
        f"Example (the string the model receives, <bos> is the beginning-of-sequence token):\n{prompt!r}\n"
    )
    open(os.path.join(out_dir, "README.txt"), "w").write(README)
    manifest: Json = {"version": version, "n": len(items), "seed": seed, "files": {}}
    for file_name in ("dev.jsonl", "eval_prompt_format.txt", "README.txt"):
        manifest["files"][file_name] = synth_data.sha256(os.path.join(out_dir, file_name))
    json.dump(manifest, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
    verify_package(out_dir, version)
    return manifest


def verify_package(out_dir: str, version: str = "v1") -> bool:
    """Raise if anything but the listed files is present, or any problem in the package occurs in a split the agent must
    not see."""
    extra = set(os.listdir(out_dir)) - FILES
    if extra:
        raise AssertionError(f"unexpected files in the agent's data package: {sorted(extra)}")
    package_ids = {
        synth_gen.problem_key(i["op"], i["a"], i["b"])
        for i in synth_data.load(version, "dev")
        if i["id"] in {json.loads(line)["id"] for line in open(os.path.join(out_dir, "dev.jsonl"))}
    }
    for split in ("heldout", "transfer_t1", "transfer_t2"):
        hidden = {synth_gen.problem_key(i["op"], i["a"], i["b"]) for i in synth_data.load(version, split)}
        if package_ids & hidden:
            raise AssertionError(f"{len(package_ids & hidden)} problems of the data package occur in {split}")
    return True
