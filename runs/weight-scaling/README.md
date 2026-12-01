# Scaling the same 132 weights

A scripted edit of Gemma 3 270M IT for arithmetic: no agent and no training.

## The edit

[`edit/spec.json`](edit/spec.json) changes the 132 weights of [the deletion edit](../weight-deletion/) by factors instead:
the 128 `down_proj` weights are multiplied by -0.5 and the 4 `gate_proj` / `up_proj` weights by 0.5.

## How it was chosen

The factors are the best of 24 pairs tried on selection problems (`weight_variants.py`).

Every choice used practice problems only; the held-out set scored the frozen edit. The commands are in
[`REPLICATE.md`](../../REPLICATE.md).

## Result

Exact match against the unedited model, paired, in points (± one standard error).

| Split | Problems | Unedited | Edited | Gain |
|---|---|---|---|---|
| **Held-out** | 2,671 | 50.84% | 57.36% | **+6.51 ± 0.75** (295 fixed, 121 broken) |
| Unseen word-problem templates | 2,204 | 51.50% | 57.58% | +6.08 ± 0.89 |
| Operand sizes outside the practice range | 680 | 19.26% | 27.35% | +8.09 ± 1.52 |
| Practice problems (a stratified 1,000) | 1,000 | 50.70% | 56.60% | +5.90 ± 1.18 |

Held-out by operation: addition +3.5 ± 1.5, subtraction +14.9 ± 1.7, multiplication +4.1 ± 0.9.

**Side effects.** On 32 texts that are not arithmetic, the mean KL from the unedited model's next-token distribution is
0.030, and the top prediction agrees on 94.6% of tokens.

## Read the result with care

- **One seed and data split.** We have not repeated the search with another.
- **The held-out set** has also scored other edits of ours.
- **Not an independent confirmation.** The held-out set had already scored the deletion edit at the same 132 weights.

## Check it

See [`../README.md`](../README.md): `scripts/verify_run.py runs/weight-scaling`.
