# Unedited Gemma 3 270M IT on MATH-500 (2026-11-03)

The starting point of this project: we reproduce the unedited-model result of Takehi, Teoh, Zhang and Khattab,
["Sparks of Weight-Space Programming"](https://rikiyat.github.io/blog/weight-space-programming/). No agent and no edit.

500 problems, 4 samples each, vLLM 0.33.0, temperature 1.0, top-k 64, top-p 0.95, up to 8,192 tokens, seed 0
([`run.json`](run.json)).

| Metric | Ours (95% CI over problems) | Authors |
|---|---|---|
| Strict accuracy (boxed answer) | 3.20% (2.2–4.3) | 2.75% |
| Lenient accuracy | 7.55% (6.0–9.4) | 6.80% |
| Answers cut off at the token limit | 8.05% (6.7–9.5) | 8.50% |
| Mean answer length in tokens | 1,565 (1,451–1,685) | 1,632 |

All the authors' values lie inside our intervals. More comparisons, per problem, level and subject, are in
[`comparison.md`](comparison.md).

## Files

| File | Contents |
|---|---|
| `samples.jsonl.gz` | the 2,000 answers with their token ids and strict and lenient grades |
| `scores.json` | the totals, with the authors' field names plus the lenient ones |
| `math500_per_problem.json` | strict results per problem, in the authors' format |
| `run.json` | model revision, sampling settings, library versions, timing |
| `comparison.md` | the report against the authors' results |

The problem texts and prompts are not included; they come from
[`HuggingFaceH4/MATH-500`](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) at the revision pinned in
`src/wsp/data.py`. The model's answers may quote them.

## Check it

On a CPU, from the repository root. The comparison needs the authors' logs (CC BY 4.0) cloned next to this repository:

```
git clone https://github.com/RikiyaT/lm_understand-logs ../lm_understand-logs
git -C ../lm_understand-logs checkout 4d09ba6
uv run python -m wsp.compare --run runs/math500-baseline
```

This grades every saved answer again against the dataset, fails if any grade or total differs, and prints the table
above. To generate the answers again, see [`REPLICATE.md`](../../REPLICATE.md). We have not checked that a new
generation gives the same answers.
