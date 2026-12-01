# Published runs

Each folder is one result we share, with what is needed to check it. Weight edits are stored as short specs against the
pinned base model, so no model weights are in this repository.

Gains are in points of exact-match accuracy on 2,671 held-out arithmetic problems (± one standard error), against the
unedited model's 50.84%. KL is how far an edit moves the model's predictions on ordinary text (lower is gentler).

## Agent runs

| Run | Agent | Held-out gain | KL |
|---|---|---|---|
| [`sonnet-5.5-recipe`](sonnet-5.5-recipe/) | Claude Sonnet 5.5 with a written screening recipe | +5.69 ± 0.67 | 0.094 |
| [`opus-5.5-no-recipe`](opus-5.5-no-recipe/) | Claude Opus 5.5, effort high, no recipe | +4.19 ± 0.69 | 0.24 |

## Scripted edits

| Run | Edit | Held-out gain | KL |
|---|---|---|---|
| [`community-scaling`](community-scaling/) | 25 neurons from 9 communities, scaled | +3.82 ± 0.63 | 0.047 |
| [`weight-deletion`](weight-deletion/) | 132 single weights deleted | +6.29 ± 0.77 | 0.100 |
| [`weight-scaling`](weight-scaling/) | the same 132 weights, scaled | +6.51 ± 0.75 | 0.030 |

## Baseline

| Run | What | Result |
|---|---|---|
| [`math500-baseline`](math500-baseline/) | the unedited model on MATH-500, 500 problems x 4 samples | 3.20% strict, 7.55% lenient; the authors' 2.75% and 6.80% lie inside our intervals |

## What a run folder holds

| Path | Contents | In |
|---|---|---|
| `inputs/` | settings and data checksums; for an agent also the exact prompt, reminders and code commit | agent runs, scripted edits |
| `edit/` | `spec.json` (which weights change, and how) and `manifest.json` (tensor hashes before and after) | agent runs, scripted edits |
| `results/` | scores against the unedited model | agent runs, scripted edits |
| `trajectory/` | what the agent did, step by step | agent runs |

The MATH-500 baseline has its own files, described in its folder. Inputs that runs share are in [`../data/`](../data/).

## Check a run

```
uv sync
uv run hf auth login                              # google/gemma-3-270m-it is gated
uv run python scripts/replicate_data.py           # the arithmetic data, checksummed
uv run python scripts/verify_run.py runs/weight-scaling              # hashes match (CPU)
uv run python scripts/verify_run.py runs/weight-scaling --evaluate   # score the edit again (GPU, a few minutes)
```

`verify_run.py` works on every agent run and scripted edit. For the baseline see its folder.

## Publish a run

`scripts/export_run.py` builds a run folder from a finished run of `run_agent.py` or `run_community_edit.py` (see its
docstring). It refuses to publish if the edit spec does not rebuild the final edit bit for bit, if an agent's inputs
differ from what the run recorded, or if a file holds a key, a local path, an e-mail address or the local user name.
Write the folder's `README.md` by hand and add a row above.
