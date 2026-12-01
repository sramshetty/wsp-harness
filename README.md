# Weight-Space Programming Harness

**Can you make a language model better by editing its weights directly, with no training?**

We let LLM agents, and our own scripts, edit the weights of a small model
([Gemma 3 270M IT](https://huggingface.co/google/gemma-3-270m-it)) so that it gets better at arithmetic. Then we score
the edited model on problems that nobody saw while editing.

## Results

Share of 2,671 unseen addition, subtraction and multiplication problems answered exactly right:

| Who edited the model | What changed | Accuracy | Gain | Side effects (KL) |
|---|---|---|---|---|
| Nobody | nothing | 50.8% | – | – |
| [Our script](runs/weight-scaling/) | 132 weights, rescaled | 57.4% | +6.5 | 0.030 |
| [Our script](runs/weight-deletion/) | 132 weights, deleted | 57.1% | +6.3 | 0.100 |
| [Claude Sonnet 5.5, given our recipe](runs/sonnet-5.5-recipe/) | 11 neurons and 6 weights | 56.5% | +5.7 | 0.094 |
| [Claude Opus 5.5, no recipe](runs/opus-5.5-no-recipe/) | 5 neurons | 55.0% | +4.2 | 0.24 |
| [Our script](runs/community-scaling/) | 25 neurons, rescaled | 54.7% | +3.8 | 0.047 |

- **Gain** is in percentage points; the standard errors are between 0.6 and 0.8.
- **Side effects** measure how much the edit changes the model on ordinary, non-arithmetic text. Lower is better.
- Each agent row is a **single run**. Without the recipe, Sonnet gained between 0 and 2 points in three runs.

All results, including what did not work, are in [`results/FINDINGS.md`](results/FINDINGS.md).

## Check a result yourself

You need [`uv`](https://docs.astral.sh/uv/), a Hugging Face account that has accepted the Gemma license, and a GPU for
the last step. No API key.

```
uv sync
uv run hf auth login
uv run python scripts/replicate_data.py                               # build the arithmetic problems
uv run python scripts/verify_run.py runs/weight-scaling               # the edit matches its checksums
uv run python scripts/verify_run.py runs/weight-scaling --evaluate    # score it again
```

Replace `weight-scaling` with any other folder in [`runs/`](runs/) except the baseline.

## How it works

1. **The agent gets** the model's weights, practice problems and four tools: a Python sandbox without network access,
   a way to run the model, and two tools that measure or estimate the effect of many candidate edits.
2. **It edits** weights. The harness refuses edits to the embedding and the final layer norm, and rescaling a whole
   weight matrix. Nothing is ever trained.
3. **The harness scores** the final edit on held-out problems, next to the unedited model, and checks the run's logs.

A run is stored as its inputs, its edit (a few lines of JSON: which weights, and by what factor) and, for agents,
everything the agent did. No model weights are stored in this repository.

## What is where

| Path | Contents |
|---|---|
| [`runs/`](runs/) | the published results; start with a run's README |
| [`REPLICATE.md`](REPLICATE.md) | how to rerun everything: data, agents, scripted edits, baseline |
| [`results/FINDINGS.md`](results/FINDINGS.md) | the key results in short tables |
| `src/wsp/harness/` | the harness: tools, sandbox, edit rules, scoring, audit |
| `src/wsp/synth/` | the arithmetic problems and how they are graded |
| `scripts/` | command-line entry points |
| `prompts/` | the prompts agents receive |
| [`data/`](data/) | inputs shared by runs |
| `tests/` | `uv run pytest tests -q` |

## Limits

- One small model, one task (arithmetic).
- The agents used tools and neuron maps that came out of our own scripted work.
- The same held-out set scored all the edits above.

## Credits / Citations

- Builds on Takehi, Teoh, Zhang and Khattab,
  ["Sparks of Weight-Space Programming"](https://rikiyat.github.io/blog/weight-space-programming/). Our MATH-500
  grading in `src/wsp/grading/` includes code from [their repository](https://github.com/RikiyaT/lm_understand-logs)
  (MIT), and our [baseline](runs/math500-baseline/) reproduces theirs.
```bibtex
@misc{takehi2026weightspace,
  title        = {{Sparks of Weight-Space Programming: LLMs can natively read \& write neural network weights}},
  author       = {Takehi, Rikiya and Teoh, Jayden and Zhang, Alex and Khattab, Omar},
  year         = {2026},
  month        = nov,
  howpublished = {\url{https://rikiyat.github.io/blog/weight-space-programming/}},
  note         = {Blog post}
}
```
- Neuron communities follow Goodfire's method ([arXiv 2611.23112](https://arxiv.org/abs/2611.23112)).
```bibtex
@misc{shilov2026largescaleneuroncommunitydiscovery,
      title={Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models}, 
      author={Igor Shilov and Thomas Fel and Tal Haklay and Lucius Bushnaq and Owen Lewis},
      year={2026},
      eprint={2611.23112},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.23112}, 
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). Gemma is provided under Google's
[Gemma Terms of Use](https://ai.google.dev/gemma/terms), which apply to the model and to models you edit from it.
