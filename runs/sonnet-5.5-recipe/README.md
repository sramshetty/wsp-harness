# Claude Sonnet 5.5 follows a screening recipe (2026-11-27)

An agent was given the weights of Gemma 3 270M IT, practice arithmetic problems, measurement tools and four hours, and
asked to raise the model's arithmetic accuracy by editing weights directly, with no training. Unlike
[the Opus run](../opus-5.5-no-recipe/), its prompt included a **written recipe**: screen groups of neurons, stack the
best on one set of problems while checking them on another, then refine to single weights
([`inputs/prompt.txt`](inputs/prompt.txt)).

## The edit

[`edit/spec.json`](edit/spec.json) changes 7,046 weights:

- **Four neuron communities** (11 MLP neurons, as whole `down_proj` columns): three communities set to 0, one doubled.
- **Six single weights** set to 0, in layers 1 (two), 2, 4, 7 and 13.

## Result

Exact match against the unedited model, paired, in points (± one standard error).

| Split | Problems | Unedited | Edited | Gain |
|---|---|---|---|---|
| **Held-out** (never visible to the agent) | 2,671 | 50.84% | 56.53% | **+5.69 ± 0.67** (240 fixed, 88 broken) |
| Unseen word-problem templates | 2,204 | 51.50% | 57.85% | +6.35 ± 0.81 |
| Operand sizes outside the practice range | 680 | 19.26% | 23.97% | +4.71 ± 1.35 |
| Practice problems (a stratified 1,000) | 1,000 | 50.70% | 55.00% | +4.30 ± 1.04 |

Held-out by operation: addition +4.9 ± 1.3, subtraction +9.6 ± 1.5, multiplication +4.1 ± 0.8.

**Side effects.** On 32 texts that are not arithmetic, the mean KL from the unedited model's next-token distribution is
0.094, and the top prediction agrees on 88% of tokens.

## The run

| | |
|---|---|
| Model | `claude-sonnet-5-5` |
| Time | 50 min of the 240 allowed |
| Turns and calls | 36 turns; 15 Python runs; 11 model calls (6 screens, 3 forward passes, 2 attributions) |
| Cost | $1.47 (the SDK's estimate) |
| Reminders | two to keep improving ([`inputs/reminders.md`](inputs/reminders.md)) |
| Code | commit and file hashes in [`inputs/config.json`](inputs/config.json) |

**Where it left the recipe.** It screened on 350 problems where the recipe asks for at least 1,000, and it ranked single
weights over the whole model where the recipe asks for the kept neurons only. On its own checks the community stack
gained about 1 point (350 problems) and the full edit about 6 (550 problems it had not used), so most of the gain came
from the six single weights.

## Trajectory

| File | Contents |
|---|---|
| [`trajectory/explanations.md`](trajectory/explanations.md) | the explanation the agent gave with every tool call; the quickest way to follow the run |
| [`trajectory/notes.md`](trajectory/notes.md) | the agent's own working notes |
| `trajectory/events.jsonl.gz` | the conversation in order: replies, thinking summaries, tool calls, reminders, usage. Tool results are cut at 2,000 characters |
| `trajectory/tool_calls.jsonl.gz` | the harness log: the code and output of every Python run, every model request and what the agent was shown |

## Read the result with care

- **One run.** Agent runs vary a lot; this is not a rate of success.
- **The recipe is ours.** It describes the method of [our scripted edits](../weight-deletion/), so this shows an agent
  carrying out a method, not finding it.
- **The agent did not start from nothing.** The community maps in [`data/community-maps/`](../../data/community-maps/)
  and the tools `screen` and `attribute` come from our earlier work.
- **The held-out set** was never shown to the agent, but we have scored other edits on it too.

## Reproduce

Checking the published edit and its score is described in [`../README.md`](../README.md). To run a new agent with the
same settings (a new run will not follow the same path), check out the commit in `inputs/config.json`, copy in
`data/community-maps/` from the current version, and run:

```
uv run python scripts/run_agent.py --run-dir ~/wsp_runs/agent/sonnet_rerun --model claude-sonnet-5-5 --screen \
    --community-maps data/community-maps/gemma-3-270m-it --screen-guidance recipe --time-limit 240 \
    --max-turns 120 --keep-going 2 --n-problems 0 --api-key-file /path/to/key
```
