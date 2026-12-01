# Published runs

## Agent runs

Agent runs we share, each with its inputs, its final edit, its scores and its trajectory. The edits are stored as short
specs against the pinned base model, so no model weights are in this repository.

| Run | Agent | Held-out gain (points) | Collateral KL |
|---|---|---|---|
| [`opus-5.5-no-recipe`](opus-5.5-no-recipe/) | Claude Opus 5.5, effort high, no screening recipe | +4.19 ± 0.69 (50.84% to 55.04%) | 0.24 |

## Baseline

| Run | What | Result |
|---|---|---|
| [`math500-baseline`](math500-baseline/) | the unedited model on MATH-500, 500 problems x 4 samples | 3.20% strict, 7.55% lenient; the authors' 2.75% and 6.80% lie inside our intervals |

## What an agent run folder holds

| Path | Contents |
|---|---|
| `inputs/` | the exact prompt and reminders, the settings and code commit, and the SHA-256 of every data file the agent saw |
| `edit/` | `spec.json` (which weights, times what) and `manifest.json` (tensor hashes before and after) |
| `results/` | scores against the unedited model |
| `trajectory/` | what the agent did, step by step |

Inputs that runs share are in [`../data/`](../data/): the neuron-community maps given to agents are in
[`../data/community-maps/`](../data/community-maps/).

## Verify an agent run

```
uv sync
uv run hf auth login                              # google/gemma-3-270m-it is gated
uv run python scripts/replicate_data.py           # the frozen arithmetic data, checksummed
uv run python scripts/verify_run.py runs/opus-5.5-no-recipe              # inputs and edit match the hashes (CPU)
uv run python scripts/verify_run.py runs/opus-5.5-no-recipe --evaluate   # score the edit again (GPU, a few minutes)
```

## Publish an agent run

`scripts/export_run.py` builds a run folder from a finished run of `run_agent.py` (see its docstring). It refuses to
publish if the edit spec does not rebuild the final edit bit for bit, if the inputs differ from what the run recorded,
or if a file holds a key, a local path, an e-mail address or the local user name. Write the folder's `README.md` by hand
and add a row to the table above.
