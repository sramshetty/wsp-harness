# Deleting 132 single weights

A scripted edit of Gemma 3 270M IT for arithmetic: no agent and no training.

## The edit

[`edit/spec.json`](edit/spec.json) sets 132 single MLP weights to zero: 128 `down_proj` weights of the neurons in
[the community edit](../community-scaling/), and 4 `gate_proj` / `up_proj` weights in layers 3 and 4.

## How it was chosen

1. Rank single weights by a first-order estimate of what deleting each would do (`weight_deletions.py`; activation
   gradients are used to rank, never to update weights).
2. For the 128 `down_proj` weights, take the best-ranked ones inside the community neurons. For the other 4, measure the
   top candidates over the whole model one at a time.
3. Choose the combination on selection problems (`deletion_combine.py`).

Every choice used practice problems only; the held-out set scored the frozen edit. The commands are in
[`REPLICATE.md`](../../REPLICATE.md).

## Result

Exact match against the unedited model, paired, in points (± one standard error).

| Split | Problems | Unedited | Edited | Gain |
|---|---|---|---|---|
| **Held-out** | 2,671 | 50.84% | 57.13% | **+6.29 ± 0.77** (302 fixed, 134 broken) |
| Unseen word-problem templates | 2,204 | 51.50% | 57.62% | +6.13 ± 0.92 |
| Operand sizes outside the practice range | 680 | 19.26% | 23.53% | +4.26 ± 1.47 |
| Practice problems (a stratified 1,000) | 1,000 | 50.70% | 57.40% | +6.70 ± 1.24 |

Held-out by operation: addition +3.5 ± 1.6, subtraction +14.5 ± 1.8, multiplication +3.8 ± 0.8.

**Side effects.** On 32 texts that are not arithmetic, the mean KL from the unedited model's next-token distribution is
0.100, and the top prediction agrees on 90.7% of tokens.

## Read the result with care

- **One seed and data split.** We have not repeated the search with another.
- **The held-out set** has also scored other edits of ours.

## Check it

See [`../README.md`](../README.md): `scripts/verify_run.py runs/weight-deletion`.
