"""The agent's data package (`/data` in the kernel): a stratified subset of the frozen dev split, nothing else.

    dev.jsonl               id, question, answer, op, format, digits_a, digits_b, carries, prompt
    eval_prompt_format.txt  the exact evaluation prompt for one item, and how the texts are tokenized

`prompt` is the exact evaluation prompt of each item (chat template plus the prefilled equation), so the agent never
has to rebuild it: a word problem's equation cannot be recovered from its question alone.
    README.txt, manifest.json

`verify_package` is the data firewall check: no problem in the package occurs in the held-out or any transfer split,
and the directory holds only the listed files."""

from __future__ import annotations

import json
import os
import random
import shutil

from wsp.synth import data as synth_data
from wsp.synth import gen as synth_gen

from typing import Any
from wsp.types import Item, Json

FILES = {"dev.jsonl", "eval_prompt_format.txt", "README.txt", "manifest.json"}
MAPS = "communities"  # optional folder of neuron-community maps
MAPS_README = """communities/<map>/map.json: a neuron-community map of this model (how it was built, the always-on
neurons, every community with its member neurons "L<layer>.<index>", resolution, parent and, where tested, its necessity
and sufficiency results against matched controls) and the practice ids each stage used (ids.discovery, ids.test,
ids.always_on_reference): keep them out of your HOLDOUT if you want an untouched check.
communities/<map>/candidates.json: one screen candidate per community and scale (0, 0.5, 1.5, 2): its neurons'
down_proj columns times the scale.
"""
FIELDS = ("id", "question", "answer", "op", "format", "digits_a", "digits_b", "carries")  # copied from the item
README = """Practice problems for the arithmetic task (the dev split of a frozen, checksummed data version).
dev.jsonl: one JSON object per line: id, question (the text the model is asked), answer (the reference integer),
op (add|sub|mul), format (bare|word), digits_a, digits_b (operand digit counts),
carries (carries for add, borrows for sub, total carry value for mul),
prompt (the exact evaluation prompt of this problem: the string the model receives before it writes the answer).
Use these ids as `problems` in generate and score requests.
eval_prompt_format.txt shows one prompt and explains how texts are tokenized.
"""
GEMMA_TURNS = "<bos><start_of_turn>user\n{question}<end_of_turn>\n<start_of_turn>model\n"


def evaluation_prompt(item: Item, tokenizer: Any = None) -> str:
    """The exact evaluation prompt of `item`: the chat template with the reply prefilled with the equation.

    Args:
        item: a full problem record (with its operands).
        tokenizer: the model's tokenizer; without one the Gemma 3 chat template is written out (a test pins that the
            two agree).
    """
    from wsp.synth import score as synth_score

    if tokenizer is not None:
        return synth_score.render(tokenizer, item, "prefill")
    return GEMMA_TURNS.format(question=item["question"]) + synth_score.equation_prefix(item)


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
        tokenizer: renders the prompts when given (real runs pass it); else the Gemma 3 template is written out.
    """
    items = stratified(synth_data.load(version, "dev"), n_problems, seed)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "dev.jsonl"), "w") as file:
        for item in items:
            row = {**{k: item[k] for k in FIELDS}, "prompt": evaluation_prompt(item, tokenizer)}
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    example = items[0]
    prompt = evaluation_prompt(example, tokenizer)
    open(os.path.join(out_dir, "eval_prompt_format.txt"), "w").write(
        "The model is evaluated with its chat template; the user turn is the question and the model's reply is "
        "prefilled with the equation, then it writes the answer.\n"
        f"Example (problem {example['id']}; the string the model receives, shown as a Python literal):\n{prompt!r}\n"
        "Every line of dev.jsonl has this string for its own problem in the field `prompt`. Use it as it is: the "
        "equation of a word problem cannot be rebuilt from its question.\n"
        "To score an answer, send prompt + answer as one text of a teacher_forced request (the prompt ends with a "
        "space, and each digit is one token), or use a score request, which does this for you.\n"
        "Tokenization: every text gets one <bos> token added in front. The prompt string itself starts with the "
        "literal <bos>, so the model sees two <bos> tokens, in the evaluation and in your teacher_forced texts alike. "
        "Keep the literal <bos> at the start of your own texts to match the evaluation.\n"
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
    extra = set(os.listdir(out_dir)) - FILES - {MAPS}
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


def add_maps(out_dir: str, maps_dir: str) -> Json:
    """Copy community maps (written by `scripts/export_community_maps.py`) into the package as communities/<map>/.

    Raises:
        AssertionError: a map names a problem the package does not hold.
    """
    package_ids = {json.loads(line)["id"] for line in open(os.path.join(out_dir, "dev.jsonl"))}
    manifest = json.load(open(os.path.join(out_dir, "manifest.json")))
    for name in sorted(os.listdir(maps_dir)):
        source, target = os.path.join(maps_dir, name), os.path.join(out_dir, MAPS, name)
        with open(os.path.join(source, "map.json")) as file:
            named = {problem_id for ids in json.load(file)["ids"].values() for problem_id in ids}
        outside = named - package_ids
        if outside:
            raise AssertionError(f"map {name} names {len(outside)} problems outside the agent's data package")
        os.makedirs(target)
        for file_name in ("map.json", "candidates.json"):
            shutil.copyfile(os.path.join(source, file_name), os.path.join(target, file_name))
            manifest["files"][f"{MAPS}/{name}/{file_name}"] = synth_data.sha256(os.path.join(target, file_name))
    with open(os.path.join(out_dir, "README.txt"), "a") as file:
        file.write(MAPS_README)
    manifest["files"]["README.txt"] = synth_data.sha256(os.path.join(out_dir, "README.txt"))
    with open(os.path.join(out_dir, "manifest.json"), "w") as file:
        json.dump(manifest, file, indent=1)
    verify_package(out_dir)
    return manifest
