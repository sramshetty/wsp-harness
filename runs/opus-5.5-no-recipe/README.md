# Claude Opus 5.5 edits five neurons of Gemma 3 270M IT (2026-11-27)

An agent was given the weights of Gemma 3 270M IT, practice arithmetic problems, measurement tools and four hours, and
asked to raise the model's arithmetic accuracy by editing weights directly, with no training. It was not given a
screening recipe. Its prompt did give general experimental advice, said that sizeable gains had been found before, and
asked for small, gentle edits ([`inputs/prompt.txt`](inputs/prompt.txt)).

## The edit

Five `down_proj` columns (3,200 weights, one column per MLP neuron), each multiplied by one factor
([`edit/spec.json`](edit/spec.json)):

| Neuron (layer.index) | Factor | The agent's reading |
|---|---|---|
| L1.702 | 0 | fires strongly on the start-of-text token; only deleting it exactly helps |
| L4.1991 | 0 | nearly constant on every token, so it acts like a bias |
| L2.1085 | 2 | |
| L11.822 | 2 | |
| L2.1639 | 1.5 | |

The readings are the agent's own hypotheses from its notes and have not been checked independently.

## Result

Exact match against the unedited model, paired, in points (± one standard error).

| Split | Problems | Unedited | Edited | Gain |
|---|---|---|---|---|
| **Held-out** (never visible to the agent) | 2,671 | 50.84% | 55.04% | **+4.19 ± 0.69** (229 fixed, 117 broken) |
| Unseen word-problem templates | 2,204 | 51.50% | 57.30% | +5.81 ± 0.82 |
| Operand sizes outside the practice range | 680 | 19.26% | 24.71% | +5.44 ± 1.43 |
| Practice problems (a stratified 1,000) | 1,000 | 50.70% | 54.20% | +3.50 ± 1.08 |

Held-out by operation: addition +5.0 ± 1.4, subtraction +7.1 ± 1.7, multiplication +2.0 ± 0.7.

**Side effects.** On 32 texts that are not arithmetic, the next-token distribution moves by a mean KL of 0.24 and the
top prediction agrees with the unedited model on 83% of tokens. This is a large shift for a small edit.

**The gentler variant** the agent found but did not submit drops L1.702. It was scored after the run
([`results/variant_without_L1.json`](results/variant_without_L1.json)): +1.61 ± 0.51 held-out, KL 0.010, 97%
agreement. So L1.702 carries about 60% of the gain and almost all of the side effects. The agent reported the trade-off
and kept the full edit because accuracy was the stated goal.

## The run

| | |
|---|---|
| Model | `claude-opus-5-5`, effort `high` |
| Time | 2 h 15 min of the 240 allowed |
| Turns and calls | 100 turns; 65 Python runs; 31 model calls (19 screens, 11 forward passes, 1 attribution) |
| Cost | $15.79 (the SDK's estimate) |
| Reminders | two, each after a final reply with over a quarter of the time left ([`inputs/reminders.md`](inputs/reminders.md)) |
| Code | commit and file hashes in [`inputs/config.json`](inputs/config.json) |

**How it ended.** The API account ran out of credit at the second reminder, so the agent never answered it. The run is
recorded as ending in `result:no_model_call`, and the saved edit was scored afterwards with
`run_agent.py --evaluate-only`. The agent's last final reply, before that reminder, had already submitted this edit.

## Trajectory

| File | Contents |
|---|---|
| [`trajectory/explanations.md`](trajectory/explanations.md) | the explanation the agent gave with every tool call; the quickest way to follow the run |
| [`trajectory/notes.md`](trajectory/notes.md) | the agent's own working notes |
| `trajectory/events.jsonl.gz` | the conversation in order: replies, thinking summaries, tool calls, reminders, usage. Tool results are cut at 2,000 characters |
| `trajectory/tool_calls.jsonl.gz` | the harness log: the code and output of every Python run, every model request and what the agent was shown |

Thinking is the API's summary, not the raw reasoning. The agent's other working files (activation arrays, full screen
results, problem-id sets) are not published.

A point worth following in the notes: midway, the agent saw its first edit read +8.5 on the problems used to choose it
and +1.3 ± 2.6 on others, dropped it, built a fresh validation set and measured the pieces again.

## Read the result with care

- **One run.** Agent runs vary a lot; this is not a rate of success.
- **Not a controlled comparison.** Sonnet 5.5 runs without a recipe gained 0 to +2.0 points, but model, effort and
  prompt all differ from this run. Sonnet 5.5 **with** a recipe gained more than this run (+5.69 ± 0.67, KL 0.094;
  run `screen_b` in
  [`FINDINGS.md`](../../results/FINDINGS.md)).
- **The agent did not start from nothing.** The community maps in [`data/community-maps/`](../../data/community-maps/) come from
  our earlier work on this model, and the tools `screen` and `attribute` were built from that work.
- **The held-out set** was never shown to the agent, but we have scored other edits on it too.
- **The bar** we set for these runs (at least +2 points, more than two standard errors, no operation worse by more than
  1 point) is met. It was written down before launch in a planning note that is not part of this repository.

## Reproduce

Checking the published edit and its score is described in [`../README.md`](../README.md). On the GPU we used, re-scoring
gives the same numbers; another GPU may differ slightly (bfloat16).

To run a new agent with the same settings (needs Linux with `bubblewrap`, a GPU and an Anthropic API key; a new run
will not follow the same path), check out the commit in `inputs/config.json`, copy in `data/community-maps/` from the
current version, and run:

```
uv run python scripts/run_agent.py --run-dir ~/wsp_runs/agent/opus_rerun --model claude-opus-5-5 --effort high \
    --screen --community-maps data/community-maps/gemma-3-270m-it --research-context --time-limit 240 \
    --max-turns 120 --keep-going 2 --n-problems 0 --api-key-file /path/to/key
```
