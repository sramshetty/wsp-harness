# Neuron-community maps

Groups of MLP neurons of Gemma 3 270M IT that work together on arithmetic, with their causal tests, found after
Goodfire's method of community discovery. Agents get them as a read-only input (`run_agent.py --community-maps`); the
published runs that used them record the SHA-256 of every file. **A published folder never changes**: rebuilt maps go in
a folder with another name.

| Folder | Built on | Communities | Screen candidates |
|---|---|---|---|
| `gemma-3-270m-it/all/` | addition, subtraction and multiplication | 1,483 | 5,932 |
| `gemma-3-270m-it/mul_units/` | multiplication, units digits | 346 | 1,384 |
| `gemma-3-270m-it/mul_wrong/` | multiplication digits the model gets wrong | 395 | 1,580 |

Each map has `map.json` (settings, always-on neurons, communities with their members and test results, and the practice
problem ids each stage used) and `candidates.json` (each community's `down_proj` columns scaled by 0, 0.5, 1.5 and 2,
as `screen` takes them). Only practice (dev) problems were used.

## How they were built

On 2026-11-21, with seed 0 (the files were exported for agents on 2026-11-26). Settings not shown are the defaults and
are recorded in each `map.json`.

```
uv run python scripts/neuron_communities.py --out-dir ~/wsp_runs/communities_v3/all
uv run python scripts/neuron_communities.py --out-dir ~/wsp_runs/communities_v3/mul_units --ops mul --places 0
uv run python scripts/neuron_communities.py --out-dir ~/wsp_runs/communities_v3/mul_wrong --ops mul --only wrong
uv run python scripts/export_community_maps.py --out-dir ~/wsp_data/communities/gemma-3-270m-it \
    ~/wsp_runs/communities_v3/all ~/wsp_runs/communities_v3/mul_units ~/wsp_runs/communities_v3/mul_wrong
```

These commands are reconstructed from the saved settings of the original runs and have not been re-run to check that
they give the same bytes.
