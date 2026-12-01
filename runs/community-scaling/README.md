# Scaling 25 neurons from 9 communities

A scripted edit of Gemma 3 270M IT for arithmetic: no agent and no training.

## The edit

[`edit/spec.json`](edit/spec.json) multiplies whole `down_proj` columns (one MLP neuron each) by fixed factors: 25 neurons in
13 layers, 21 set to 0, two doubled and two scaled by 1.5 (16,000 weights).

## How it was chosen

1. Group MLP neurons into communities that act together on arithmetic (`neuron_communities.py`).
2. Screen every multiplication community at four scales (`community_edits.py`).
3. Stack the best ones greedily, adding a piece only while the stack improves on selection problems and no operation
   drops by more than 0.5 points (`community_stack.py`). The result is the stack named `greedy-9`.

Every choice used practice problems only; the held-out set scored the frozen edit. The commands are in
[`REPLICATE.md`](../../REPLICATE.md).

## Result

Exact match against the unedited model, paired, in points (± one standard error).

| Split | Problems | Unedited | Edited | Gain |
|---|---|---|---|---|
| **Held-out** | 2,671 | 50.84% | 54.66% | **+3.82 ± 0.63** (193 fixed, 91 broken) |
| Unseen word-problem templates | 2,204 | 51.50% | 54.17% | +2.68 ± 0.67 |
| Operand sizes outside the practice range | 680 | 19.26% | 22.65% | +3.38 ± 1.10 |
| Practice problems (a stratified 1,000) | 1,000 | 50.70% | 54.60% | +3.90 ± 0.97 |

Held-out by operation: addition +3.1 ± 1.2, subtraction +6.8 ± 1.4, multiplication +2.7 ± 0.8.

**Side effects.** On 32 texts that are not arithmetic, the mean KL from the unedited model's next-token distribution is
0.047, and the top prediction agrees on 93.5% of tokens.

## Read the result with care

- **One seed and data split.** We have not repeated the search with another.
- **The held-out set** has also scored other edits of ours.

## Check it

See [`../README.md`](../README.md): `scripts/verify_run.py runs/community-scaling`.
