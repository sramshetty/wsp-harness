"""Stage 1: render the chat-template prompt strings (main env: needs transformers, datasets).

    python -m wsp.prompts --out ~/wsp_runs/baseline/prompts.jsonl [--limit N]

Writes one row per problem: {id, problem, answer, prompt}. `prompt` is the rendered STRING the authors passed to the
generator. The token ids each backend actually used are recorded by stage 2 (wsp.generate), not here.
"""

from __future__ import annotations

import argparse
import json
import os

from wsp.grading import mathqa

from typing import Any


def chat_prompt(tokenizer: Any, problem: str) -> str:
    """The authors' prompt: problem + instruction as the user turn, rendered to a STRING by the chat template."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": mathqa.build_prompt(problem)}], tokenize=False, add_generation_prompt=True
    )


def main() -> None:
    """Command line: build the prompt files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, help="first N problems only (smoke tests)")
    args = parser.parse_args()
    from wsp import data, model

    rows = data.load_math500()[: args.limit]
    tokenizer = model.load_tokenizer()
    out_path = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as file:
        for row in rows:
            file.write(json.dumps({**row, "prompt": chat_prompt(tokenizer, row["problem"])}, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} prompts to {out_path}")


if __name__ == "__main__":
    main()
