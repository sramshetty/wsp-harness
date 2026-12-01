# Key results

Can Gemma 3 270M IT be made better at arithmetic by editing its weights directly, with no training, by a script or by an
LLM agent? Builds on Takehi, Teoh, Zhang and Khattab,
["Sparks of Weight-Space Programming"](https://rikiyat.github.io/blog/weight-space-programming/).

**How to read the numbers.** Unless a row says otherwise, "gain" is the change in exact-match accuracy on 2,671 held-out
arithmetic problems that no agent sees, paired against the unedited model (**50.84%**), in percentage points ± one
standard error. "KL" is how far an edit moves the model's next-token predictions on 32 non-arithmetic texts (lower is
gentler). "Published" means the repository holds what is needed to check the number.

## Agents editing the model

| Run | Agent and setup | Edit | Gain | KL | Time, cost | Check |
|---|---|---|---|---|---|---|
| Basic tools | 6 Sonnet and 3 Haiku runs: Python and forward passes only | none submitted (3 Sonnet runs quit at once) | 0 | – | – | not published |
| `screen_a` | Sonnet 5.5, screening tools | 3 single weights | +2.0 ± 0.5 | 0.004 | 5 min, $0.30 | not published |
| `screen_a2` | Sonnet 5.5, community maps named, reminders to continue | none submitted | 0 | – | 37 min, $1.03 | not published |
| `screen_a3` | as `screen_a2`, larger screens allowed | 4 neuron communities | +1.95 ± 0.60 | 0.014 | 28 min, $0.92 | not published |
| `screen_b` | as `screen_a3`, **with a written recipe** | 4 communities, 6 single weights | **+5.7 ± 0.7** | 0.094 | 50 min, $1.47 | [published](../runs/sonnet-5.5-recipe/) |
| `opus_o1` | **Opus 5.5, no recipe**, told that large gains exist and to edit gently | 5 neurons | **+4.2 ± 0.7** | 0.24 | 2 h 15 min, $15.79 | [published](../runs/opus-5.5-no-recipe/) |
| `opus_o1`, variant | the same without one neuron; found by the agent, scored afterwards | 4 neurons | +1.6 ± 0.5 | 0.010 | – | [published](../runs/opus-5.5-no-recipe/) |

## Scripted edits (no agent, no training)

| Edit | What changes | Gain | KL | Check |
|---|---|---|---|---|
| Positive control | attention output projections of 2 layers, moved toward in-context behaviour (a closed-form fit) | +2.7 ± 0.6 (from 51.03%, on Apple MPS) | 0.009 | `scripts/run_control.py` |
| Community scaling | 25 MLP neurons from 9 communities, mostly zeroed | +3.8 ± 0.6 | 0.047 | [published](../runs/community-scaling/) |
| Weight deletion | 132 single weights in those communities and in neurons found by a model-wide ranking | +6.3 ± 0.8 | 0.100 | [published](../runs/weight-deletion/) |
| Weight scaling | the same 132 weights, scaled instead of deleted | **+6.5 ± 0.8** | 0.030 | [published](../runs/weight-scaling/) |

## Repairing a planted fault

Four MLP neurons are scaled down, which drops accuracy from 50.84% to 22.05%. "Recovered" is the share of that loss an
agent's edit wins back. The bar set in advance (at least half, in 2 of 3 runs) was **not met**.

| Agent and tools | Runs that recovered accuracy | Recovered by those runs | Check |
|---|---|---|---|
| Haiku 5.5, basic tools | 1 of 9 | 3% | not published |
| Sonnet 5.5, basic tools | 4 of 9 | 15% to 40% | not published |
| Haiku 5.5, plus reconstruction-error tools | 0 of 4 (one run lost a further 19%) | – | not published |
| Sonnet 5.5, plus reconstruction-error tools (pilot) | 2 of 2 | 24% and 40% (each edit touched 2 of the 4 neurons) | not published |

## Benchmark

| Result | Check |
|---|---|
| We reproduce the authors' unedited MATH-500 baseline: 3.2% strict (95% CI 2.2–4.3; theirs 2.75%). | [published](../runs/math500-baseline/) |
| The suite (addition, subtraction, multiplication) is frozen and checksummed; the unedited model scores 50.84% held-out and 19.3% on operand sizes outside the practice range. | `scripts/replicate_data.py` recreates the data |

## Limits

- **One run per setup** in the `screen_*` and `opus_o1` rows, and run-to-run variance is large.
- **Agent setups are not controlled comparisons:** Opus and Sonnet differ in model, effort and prompt; in the repair
  runs, prompts and budgets varied.
- **The `screen_*` and `opus_o1` agents did not start from nothing:** their tools and community maps came from our
  scripted work.
- **The scripted community and weight edits use one seed and data split**, and the two 132-weight edits are not
  independent confirmations.
- **The held-out set was scored many times** across these experiments.
