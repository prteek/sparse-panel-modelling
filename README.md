---
title: sparse-panel-modelling
updated: 2026-12-01
---

# sparse-panel-modelling

Smooth levels from sparse, gappy panels, on hourly PM2.5 and PM10 from 12 Beijing stations. This repo holds
everything for the blog post [Smooth Levels from Sparse, Gappy Panels](https://huggingface.co/blog/prteek/sparse-panel-modelling)
on Hugging Face: the write-up, the code it runs, and the Hugging Face artefacts built from the same code.

**Blog:** https://huggingface.co/blog/prteek/sparse-panel-modelling · **Live app:** https://huggingface.co/spaces/prteek/sparse-panel-demo · **Model:** https://huggingface.co/prteek/sparse-panel-demo · **Data:** https://huggingface.co/datasets/prteek/sparse-panel-demo

## Why

Panels of readings, such as prices, sensors or surveys, are often sparse and gappy. Some units are read on few days,
some have long gaps, and some lose a series entirely, yet people still need each unit's prevailing level every day.
This project shows, on 12 Beijing stations where the full data gives the true answer, how one network with pooling
and a roughness penalty recovers that level from deliberately thinned data. It also shows where simple baselines do
as well. The audience is readers of the blog post and anyone reusing the method, for example for the price model.

## Objectives

1. **Accurate level from sparse data:** lower error vs the true level than the ±15-day mean, in every station group,
   including gaps, very sparse stations and a dropped series. Done when the post's numbers show it. Target: TBD.
2. **Honest uncertainty:** 95% bands that cover 0.95 ± 0.02 on held-out stations, without needing the full data to
   calibrate them.
3. **Reproducible and public:** the post, the live demo, the dataset and the model code all come from one library;
   `tests/` and CI keep them in step.

## Measurements

- **Level error** (primary): hour-weighted mean absolute log error of the prediction against the true level, the
  31-day centred mean of log full-data daily means. Reported by day type (observed / unobserved / other pollutant
  observed / gap) and by station group (regular, sparse, very sparse, long gap, dropped series).
  Computed by `sparse_panel.evaluate` (post) and `dataset/precompute.py` (demo).
- **Bias:** mean log(prediction / truth), with the same groups.
- **Selection score:** the same error on the sparse readings of the next 15 days, from the 12-fold look-ahead CV
  (`sparse_panel.cv`, cutoffs 2016-03-20 → 2017-02-13). Use it to pick settings; never report it as the result.
- **Band coverage and width:** share of days inside the 95% band and the band's half-width. The known answer is the
  same network fitted on the full data. K is set on some stations and checked on the others (`sparse_panel.intervals`).
- **Protocol:** the post uses `thin_uniform` (Poisson 1.2 hours per station-day, 2 gaps of 20–60 days, seeded; Dingling
  PM10 dropped, Huairou 15% of days). The demo uses `thin_by_label` at λ = 1.2. Station-file order is pinned by
  `BLOG_STATION_ORDER`.

## Baseline

| Setting | Joint network | Single-target | ±15-day mean | Date (telemetry) |
|---|---|---|---|---|
| Post, gap blocks, PM10 / PM2.5 | 0.144 / 0.161 | 0.135 / 0.148 | 0.384 / 0.401 | 2026-10-09 |
| Post, dropped series | 0.144 | 0.182 | 0.156 | 2026-10-09 |
| Post, all station-days, with the Jensen correction | 0.123 (bias −0.002) | — | — | 2026-11-25 |
| Demo, λ = 1.2, bias-corrected: regular / sparse / very sparse / long gap / dropped | 0.126 / 0.123 / 0.147 / 0.120 / 0.143 | not re-scored | 0.162 / 0.243 / 0.460 / 0.171 / 0.148 (2026-10-26) | 2026-11-25 |
| Bands, 95%, K = 1.22 | coverage 0.95–1.00, ±0.13 to ±0.19 | | | 2026-11-25 |

Raw sparse readings miss the true level by 0.84 (PM2.5) and 0.70 (PM10). Without the correction, the joint network
sits −0.11 log low. Experiment (untracked): a GBM tuned against the MA on four clean stations scores 0.141–0.142 on
station-days with data, beating the network (2026-11-20).

## Current bottleneck

**The post's main results still carry the −0.11 log bias.** The Jensen correction removes it (−0.106 → −0.002) and
cuts the level error from 0.153 to 0.123, the biggest measured gain available. It is used only in the post's bands
section and the demo; the CV, the post's earlier results and the model card use the uncorrected fit.
Evidence: `experiments/intervals/results/bias.md`.

Next in line: the CV-chosen smoothing sits at the edge of the grid and flattens short episodes. The GBM experiments
suggest that tuning against a level on clean stations picks very different roughness than the look-ahead CV does.

## Out of scope

- Covariates (weather, traffic) and forecasting: the task is the prevailing level, not tomorrow's reading.
- Re-tuning the demo per scenario or station group.
- Paid Space hardware.

## Files

```
sparse_panel/          shared library, used by everything below
  data.py              UCI download, daily means; the blog's uniform thinning and the demo's label-based thinning
  model.py             the joint two-target network (fit / predict; opt-in bias correction and row weights)
  intervals.py         confidence bands: bootstrap ensemble, calibration factor K, bands
  baselines.py         31-day truth, ±15-day mean with area fallback
  cv.py                the blog's look-ahead CV and best_config()       python -m sparse_panel.cv
  interp_cv.py         the blog's gap-filling CV                        python -m sparse_panel.interp_cv
  evaluate.py          the blog's final fit and evaluation table        python -m sparse_panel.evaluate
  paths.py             data/, results/, outputs/
results/               tracked CV and evaluation results; the blog post reads cv_results.csv
blog/                  Quarto write-up -> markdown for the Hugging Face article editor
  index.qmd            the blog post; renders to sparse-panel-modelling.md, figures to assets/
  _hf-markdown.lua     writes inline maths as \\( ... \\) for the article editor
  thumbnail.png        the article's cover image (hand-picked, not generated)
space/                 Gradio app (app.py), Space card and requirements
dataset/               precompute.py (builds the demo's tables in outputs/) and the dataset card
model/                 model card and a runnable example (model.py is copied from sparse_panel/)
publish.toml           what `hf publish` uploads: any of dataset / space / model
wait_for_space.py      CI: wait until the Space runs the uploaded app
tests/                 checks that the blog's sparse data is reproduced exactly
experiments/           side studies not in the post's pipeline (not yet in git) (gbm/: boosting vs the network,
                       with roughness from the look-ahead CV, supervised on clean stations, or set by hand; intervals/:
                       the bias correction and the band schemes behind the post's "Confidence bands" section)
data/, outputs/        downloaded data and generated tables (not in git)
telemetry.md           dated log of experiments, decisions and changes, newest first
todolist.txt           work queue and experiment backlog (Todo+)
```

## Common tasks

```bash
uv sync                                                    # library + app + blog + dev groups

QUARTO_PYTHON=.venv/bin/python quarto render blog/index.qmd # blog markdown + assets/ figures (~1 min; downloads data on first run)
uv run python -m sparse_panel.cv                           # re-run the blog's CV (slow; rewrites results/)

uv run python dataset/precompute.py                        # demo tables in outputs/ (~20 s)
uv run python space/app.py                                 # app on http://127.0.0.1:7860
uv run hf publish -m "message" space                       # publish (targets: dataset, space, model; default all)

uv run pytest -q
```

## Publishing from CI

Pushes to `main` publish to Hugging Face through `.github/workflows/` (each can also be run by hand), using the
`HF_TOKEN` repository secret:

- `publish-space.yml`: when `space/` changes; uploads the app and waits until the Space runs it
  (restarting it once if the upload didn't trigger a rebuild)
- `publish-model.yml`: when `sparse_panel/model.py` or `model/` changes; runs the example, then uploads
- `publish-dataset.yml`: when the dataset card changes; uploads the card only. The tables are rebuilt with
  `precompute.py` and published by hand (`uv run hf publish -m "message" dataset`), so the published predictions
  stay exactly the ones fitted and checked locally.

The blog's sparse data depends on the order the station files are stacked in, which is pinned in
`sparse_panel.data.BLOG_STATION_ORDER`; the test fails if the data stops matching.

Project notes for the blog post, the demo and the repo: this README (objectives, metrics, baseline, bottleneck),
`telemetry.md` (what was tried and decided, and why), `todolist.txt` (what's next).

Data: Beijing Multi-Site Air Quality, Song Chen (2017), UCI Machine Learning Repository, CC BY 4.0.
