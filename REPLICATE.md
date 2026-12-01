# Replicating the experiments

## What you need
- Linux or WSL, a CUDA GPU (the model is small; a run uses a few GB), 16 GB of RAM, about 20 GB of free disk for the
  Python environment and the model cache, plus 1 to 2 GB for each agent run, and `bubblewrap` (`apt install bubblewrap`)
  for the agent sandbox.
- Python 3.11 and [`uv`](https://docs.astral.sh/uv/).
- A Hugging Face account that has accepted the Gemma license, and an Anthropic API key with a spend cap.

## Developing on macOS
Real runs need Linux (the `bwrap` sandbox, and CUDA for the reported numbers). For development on Apple Silicon the
device is chosen automatically (`WSP_DEVICE` overrides it; mps or cpu here) and the harness runs with
`--sandbox plain`, which does NOT isolate the agent's code: use it for smoke tests, not for real agent runs.
Numbers from mps or cpu will not match the CUDA ones exactly.

## Install
```
uv sync                  # default groups: dev and the Claude Agent SDK
uv run hf auth login     # for the gated model
```
The model (`google/gemma-3-270m-it`, revision `ac82b4e820549b854eebf28ce6dedaf9fdfa17b3`) downloads on first use.
Set `HF_HOME` if the model cache should live somewhere other than your home folder.

## Recreate and verify the data
```
uv run python scripts/replicate_data.py          # writes results/synth/v1, or checks it if it exists
```
The generator is deterministic (standard library, seed 0). The script freezes the dev, held-out and two transfer
splits and checks their SHA-256 against the values pinned in `src/wsp/synth/data.py`:

| file | sha256 |
|---|---|
| dev.jsonl.gz | cc596389b55b44ca2799ffcbf195297617793d94c9b97a6039e2c32fd6025756 |
| heldout.jsonl.gz | b334cc1eee7d7fc47ccc54aacabcba5ddd6e420b68cb784bef32bb5cbb1467c3 |
| transfer_t1.jsonl.gz | 21e0956ac4ff3fc922845bbdaeb1139e82a9fba6d092c4d0a777ac45191ced96 |
| transfer_t2.jsonl.gz | ddfe108ed63afb8a4daf9869c264f67b69032c4c4353b474698eb3c43b1a1337 |

A frozen version is never edited: a change is a new version. The tests regenerate the data into a temporary folder
when `results/synth` is absent.

## MATH-500 baseline
The published answers are in `runs/math500-baseline/`. To grade them again and compare with the authors' results (CPU):
```
git clone https://github.com/RikiyaT/lm_understand-logs ../lm_understand-logs
git -C ../lm_understand-logs checkout 4d09ba6
uv run python -m wsp.compare --run runs/math500-baseline
```
To generate the answers again (GPU), build the separate vLLM environment once (it pins its own torch; about 15 GB of
disk while installing, then `uv cache clean`), which also needs a C compiler:
```
uv venv --python 3.11 ~/venvs/wsp-vllm
uv pip install --python ~/venvs/wsp-vllm/bin/python -r envs/vllm-requirements.txt
```
then render the prompts, generate, grade and compare:
```
RUN=~/wsp_runs/baseline
uv run python -m wsp.prompts --out $RUN/prompts.jsonl
VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=src ~/venvs/wsp-vllm/bin/python -m wsp.generate --backend vllm \
    --prompts $RUN/prompts.jsonl --out $RUN/vllm
uv run python -m wsp.evaluate --prompts $RUN/prompts.jsonl --run $RUN/vllm
uv run python -m wsp.compare --run $RUN/vllm --out $RUN/vllm/comparison.md
```
`VLLM_USE_FLASHINFER_SAMPLER=0` is needed where the CUDA compiler is not installed. The published run took about four
and a half minutes of generation.

## Check the install
```
uv run pytest tests -q
```
GPU tests skip without CUDA.

## Run an agent
Keep the API key in a file with mode 600 outside the repository, then:
```
uv run python scripts/run_agent.py --run-dir ~/wsp_runs/agent/run1 --task task \
    --model claude-haiku-5-5 --budget 60 --max-turns 300 --api-key-file /path/to/key
```
The run folder must not exist. The agent gets the dev split and a budget of model calls; at the end the final edit
is scored on the whole held-out split, paired against the unedited model, and also on the two transfer splits
(unseen word templates; operand sizes outside the practice range) and on ordinary text, to show collateral damage. Outputs are in the run folder
(`run/evaluation.json`, `run/events.jsonl`, `harness.log`). Options: `--lora --lora-required`, `--hooks`,
`--hooks-guidance {none,hint,recipe,recipe_exact}`, `--eval-heldout N`; `--evaluate-only` re-scores a finished run.
A Haiku run costs about $0.5 to $2.

`--prompt-version v2` (the default) renders the prompt from the Jinja templates in `prompts/v2`, which describe each
problem's `prompt` field and the `score` request; `--prompt-version v1` gives the prompts of the earlier runs.

## Run the positive control
```
uv run python scripts/run_control.py --run-dir ~/wsp_runs/control/c1
```
No agent and no API key: the script carries a known closed-form edit (in-context distillation into the attention output
projections of layers 10 and 12) through the same tools, budget, logs, evaluation and audit as an agent run. It takes
12 model calls and a few minutes. Expect about +2.7 points on the held-out set (measured on Apple MPS: 51.03% to
53.76%, SE 0.63, 180 answers fixed and 107 broken). If it gives much less, look for a fault in the harness before
judging agent runs. Results are in `control_summary.json` and `run/evaluation.json`.

## Run several runs and compare them
```
uv run python scripts/run_batch.py plan.json        # runs what is not there yet, then writes ROOT/summary.md
uv run python scripts/run_batch.py --summarize ROOT # only rebuilds the table
```
A plan is a JSON file naming a root folder and a list of agent or control runs with their options (the format is at
the top of `src/wsp/harness/batch.py`). The table has one row per run: the held-out gain with its standard error, the
transfer splits, the best gain the agent itself measured, and the collateral KL. To start an agent from an earlier
edit instead of from the unedited model, pass `--start-edit RUN_FOLDER` to `run_agent.py` (for example a control run);
the comparison stays with the unedited model.

## Scripted edits
The three published edits made without an agent come from one chain of scripts. Each reads the previous one's output;
outputs go outside the repository. All choices are made on practice problems, with seed 0. Needs a GPU; the whole chain
takes about four hours.
```
OUT=~/wsp_runs/scripted

# 1. neuron communities: built on multiplication errors and on multiplication units digits
uv run python scripts/neuron_communities.py --ops mul --only wrong --out-dir $OUT/communities/mul_wrong
uv run python scripts/neuron_communities.py --ops mul --places 0 --out-dir $OUT/communities/mul_units

# 2. screen every community at four scales, then stack the best on all three operations (the stack greedy-9)
uv run python scripts/community_edits.py --communities $OUT/communities/mul_wrong $OUT/communities/mul_units \
    --batch-size 64 --out-dir $OUT/screen
uv run python scripts/community_stack.py --screen-dir $OUT/screen --objective-ops add sub mul --max-op-loss 0.5 \
    --out-dir $OUT/stack

# 3. rank and delete single weights, check how the chosen sets combine, then try other factors at the same places
uv run python scripts/weight_deletions.py --stack-dir $OUT/stack --screen-dir $OUT/screen --out-dir $OUT/deletions
uv run python scripts/deletion_combine.py --results $OUT/deletions/results.json --stack-dir $OUT/stack \
    --combination stack:greedy-9 --combination stack:greedy-9+global/reads/measured/4 \
    --combination community/writes/first/128 --combination global/reads/measured/4 \
    --combination community/writes/first/128+global/reads/measured/4 \
    --combination community/writes/first/128+global/reads/measured/4+community/reads/first/32 \
    --combination community/writes/first/128+global/reads/measured/4+pool/reads/measured/8 \
    --out-dir $OUT/combine
uv run python scripts/weight_variants.py --results $OUT/deletions/results.json --out-dir $OUT/variants

# 4. apply each frozen edit through the harness and score it on the held-out problems
uv run python scripts/run_community_edit.py --stacks $OUT/stack/stacks.json --stack greedy-9 \
    --run-dir $OUT/confirm/community-scaling
uv run python scripts/run_community_edit.py --deletions $OUT/deletions/results.json \
    --deletion-set community/writes/first/128 --deletion-set global/reads/measured/4 \
    --run-dir $OUT/confirm/weight-deletion
uv run python scripts/run_community_edit.py --deletions $OUT/deletions/results.json \
    --deletion-set community/writes/first/128@-0.5 --deletion-set global/reads/measured/4@0.5 \
    --run-dir $OUT/confirm/weight-scaling
```
The names `greedy-9` and the two weight sets, and the factors -0.5 and 0.5, are what our run chose; on another GPU,
check in each step's `summary.txt` that your run chose the same before applying them. To check the published edits
themselves, without rerunning the chain, use `verify_run.py` (next section).

The community maps given to agents are described in `data/community-maps/README.md`.

## Published runs
`runs/` holds the results we share: agent runs, scripted edits and the baseline. `scripts/verify_run.py` checks an
edit against its recorded hashes and, with `--evaluate`, scores it again without an agent or API key; see
`runs/README.md`.

## What to expect
- The unedited model's exact match on the held-out set (2,671 items) is about 50.8% (it varies by about 0.2 points
  between GPUs).
- Agent runs are stochastic: compare several runs and report standard errors, not single numbers.
- Re-scoring a saved edit is deterministic apart from small bfloat16 differences between GPUs.
- `results/FINDINGS.md` lists the key results and what is published to check each one.

## Optional components
Interpretation tools (sparse autoencoders and transcoders from Gemma Scope):
```
uv sync --group interp
uv run python scripts/fetch_scope.py --calibrate      # downloads and hashes the files; needs the GPU
```
then add `--interp` to `run_agent.py`.

Repair task (a checkpoint with four damaged MLP neurons):
```
uv run python scripts/make_fault.py --out-dir ~/wsp_runs/fault1
```
then run with `--task repair --model-dir ~/wsp_runs/fault1/damaged`.
