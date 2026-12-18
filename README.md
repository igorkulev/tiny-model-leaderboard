# Tiny Model Leaderboard

Interactive leaderboard for open-weight small models, powered by pairwise
Bradley–Terry ratings. The chart compares Elo-style ratings against parameter
count and estimated inference memory, with a best-so-far Pareto staircase.

The chart is rebuilt and deployed to GitHub Pages automatically. Benchmark data
is fetched at build time from
[`nunodonato/tinyleague`](https://github.com/nunodonato/tinyleague); no data is
committed to this repository.

## What the charts show

**Chart 1 — Rating vs. parameters**

- Each bubble is a model. Size reflects how many benchmarks a model reports;
  color shows match score percentage.
- The dashed staircase is the best-so-far frontier in parameter count.
- Hover for rating, record, matches, 95% bootstrap CI, and model ID.

**Chart 2 — Rating vs. estimated memory footprint**

- Memory = weight memory + KV cache.
- Weight precision: selectable 1–8 or 16 bits (default 8 bits = 1 byte/param).
- Context: slider plus numeric K-token field (`32` = 32K = 32,768 tokens).
- KV cache: independent llama.cpp `--cache-type-k` / `--cache-type-v`
  selectors (`bf16` default). KV bytes per token use each model's reported
  average BF16 rate at its reference context, capped at native context, scaled
  by the selected K/V precision.
- VRAM budget: slider plus numeric GB override. Only fitting models are shown
  and the x-axis is limited to the budget.
- Dashed Pareto staircase steps through models in footprint order.

## Method

- One match per unordered model pair: on shared benchmarks the model winning
  more benchmarks takes the match; equal wins is a tie. Zero-overlap pairs play
  no match.
- Regularized Bradley–Terry fit (`lambda = 1.0`) by Newton's method.
- Ties are half-wins; ratings use the Elo scale
  `1500 + (400 / ln 10) * theta`, so 400 points is 10:1 odds.
- Bootstrap 95% confidence intervals resample matches with a deterministic
  seed (`--seed 42`).
- Dependencies are NumPy and the Python standard library only.

## Local usage

Requires Python 3.10+ (3.12 recommended) and Node.js only if you want to
syntax-check the generated chart JavaScript.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt

python fetch_data.py          # download upstream data into data/
python -m unittest discover -s tests -v
python pairwise_rating.py     # writes outputs_pairwise/
python build_chart.py         # writes site/index.html
```

Open `site/index.html` in a browser. The chart loads Plotly from a CDN.

Useful options:

```bash
python fetch_data.py --ref 3a25c3a   # pin upstream commit for reproducibility
python pairwise_rating.py --help
python build_chart.py --out site/index.html
```

## Repository layout

| Path | Purpose |
|---|---|
| `fetch_data.py` | Download upstream `models.json` / `scores.json`, flatten to website score rows, write `data/` |
| `pairwise_rating.py` | CLI entrypoint for the rating pipeline |
| `tl_pairwise/` | Matrix building, match construction, Bradley–Terry fitting, validation, reports |
| `build_chart.py` | Render the self-contained interactive chart into `site/index.html` |
| `tests/` | Standard-library `unittest` suite (no pytest) |
| `docs/` | Implementation notes / plans |
| `.github/workflows/pages.yml` | Scheduled/manual fetch → test → build → Pages deploy |

Generated directories (`data/`, `outputs_pairwise/`, `site/`) are gitignored and
rebuilt by the workflow.

## GitHub Actions and Pages

The workflow runs on:

- pushes to `main`,
- a daily schedule (`06:17 UTC`),
- manual **Run workflow** dispatches (optionally pinning the upstream ref).

To enable deployment after pushing the repo:

1. Create an empty GitHub repository and add it as `origin`.
2. Push `main`.
3. In **Settings → Pages**, set **Source** to **GitHub Actions**.
4. Run or wait for the workflow; the Pages URL appears in the deploy job.

Scheduled workflows in public repos pause after 60 days without repository
activity; re-enable from the Actions tab or push a commit if that happens.

## Data attribution and license

Code is MIT licensed (see `LICENSE`). Benchmark data is fetched from
[Tiny League](https://tinyleague.org) and licensed CC BY 4.0: *Benchmark data
from Tiny League (https://tinyleague.org), CC BY 4.0.* This independent project
is not affiliated with Tiny League; see `NOTICE` for details.
