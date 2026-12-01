---
title: sparse-panel-modelling telemetry
updated: 2026-12-01
---

Error = hour-weighted mean absolute log error against the true level (31-day centred mean of log full-data daily
means) unless stated otherwise; see README `Measurements`. Entries before 2026-12-01 were rebuilt from the git
history of `decisions.md` and `summary.md` and from `experiments/*/results/` (untracked, dated by file time).

## 2026-12-01

### Change: project docs moved to README + telemetry.md + todolist.txt
- `summary.md` and `decisions.md` were folded into this log and the README's `Baseline` / `Current bottleneck`.
  Their history was rebuilt from all 23 commits in the repo (10 touched `decisions.md` and 9 touched `summary.md`),
  plus the paper's original notes (`paper/notes/` @ 6ca077e).
- Checked on the live sites: the article, including its "Confidence bands" section, is published, and the three CI
  publish workflows have passed since 2026-10-27 (`gh run list`). The matching todos are archived.

## 2026-11-26

### Change: why the time basis is padded
- `TimeBasis` places bump centres one spacing beyond both ends of the day grid, so the first and last days are
  covered from both sides like any other day. Without the padding the series is poorly supported at the edges. No
  behaviour change; the reasoning is now a comment in `sparse_panel/model.py`. (commit 3afc917)

## 2026-11-25

### Finding: the log of a few-hour mean sits below the day's mean by b(1/n − 1/24)
- On the full hourly data the gap is −0.17 at 1 hour and −0.08 at 2 hours. The implied b ≈ 0.17–0.19 for both
  pollutants (`experiments/intervals/bias.py`, `results/bias.md`).
- Tying b to the model's σ²/2 overshoots (+0.13 to +0.20), because σ also carries between-day noise.
  (migrated from decisions.md @ 4cc5372)

### Experiment: Jensen correction in the NLL
- **Hypothesis:** the −0.11 log bias comes from logging few-hour means, so an n-hour reading should be expected at
  μ − b(1/n − 1/24).
- **Setup:** `cfg["jensen"]` with b learned per pollutant, on its own learning rate 0.05 (the default 5e-3 leaves b at
  0.08 after 100 steps). Joint network, blog settings, blog scenario data.
- **Result:** learned b = 0.178 for both pollutants. Bias −0.106 → −0.002, error 0.153 → 0.123 across all
  station-days. Long gap 0.156 → 0.109; dropped series 0.144 → 0.138, which now sits +0.043 above the truth.
- **Decision:** Continue, opt-in. Off by default, so the post's earlier results, the Space and the model card are
  unchanged (the default fit is checked identical to before). The demo and the post's bands section use it.
- **Next:** re-run the blog's CV with the correction on (see todolist). (migrated from decisions.md @ 4cc5372)

### Decision: the level is the model's smoother, not the 31-day MA
- Even fitted on the full data, the network (roughness 1e5) is 0.11 log from the 31-day MA. That gap is a difference
  of definition, and more data doesn't remove it. Bands are for the smoother, and their known answer is the same
  network fitted on the full data. (migrated from decisions.md @ 4cc5372)

### Experiment: confidence bands from a row-weighted bootstrap ensemble
- **Setup:** 10 fits from scratch, Jensen correction on, Exp(1) NLL weights per station-day
  (`experiments/intervals/intervals.py`, modelled on the Bricklane price model's `intervals.py`). Band = mean ± z·K·sd.
  K is set on six stations and checked on the other six.
- **Result:** K = 1.22. 95% coverage is 0.95–0.97 on regular groups, 1.00 on long gaps and the very sparse station,
  and 0.99 on the dropped series. Half-widths are ±0.13 on observed days and up to ±0.19 at the very sparse station
  and the dropped series.
- **Interpretation:** per-day or per-week weights shared by all stations spread the ensemble evenly (sd ~0.10
  everywhere), so after scaling they under-cover the sparse and dropped series (0.90–0.93). Seeds alone give almost
  no spread (K = 26). An earlier pass scored against the 31-day MA needed a floor c ≈ 0.12 for the definition gap,
  and that floor is the only reason it favoured per-day weights. The 80% band at the same K over-covers (0.87):
  errors have heavier tails than a Gaussian.
- **Decision:** Continue. Shipped in the post, the dataset and the library (`sparse_panel/intervals.py`).
  (migrated from decisions.md @ 4cc5372)

### Change: confidence bands in the post, the dataset and the demo's precompute
- The post gains a "Confidence bands" section with K = 1.22 against the full-data fit, checked on six held-out
  stations. That section uses the corrected model; the post's earlier results keep the original one.
- The demo's networks use the bias correction, and the joint network is a 10-member ensemble mean with a 95% band.
  K is set on the four regular stations against the full-data joint fit: 1.09 / 1.10 / 1.18 for λ = 0.5 / 1.2 / 3.
  Regular-station half-widths go ±0.22 → ±0.14 → ±0.11 as data grows; coverage on the degraded labels is
  0.91–1.00.
- New dataset tables `full_fit.parquet` and `bands.parquet`; `predictions.parquet` gains `lower` and `upper`.
- The app showed the band for a while, then went back to its simpler view (three estimators against the 31-day MA),
  so the bands live only in the post and the dataset.
- `publish.toml` now lists the dataset's tables by name, because `outputs/` also holds experiment caches.
  (migrated from decisions.md @ 4cc5372)

### Decision: one thinning level in the demo
- The "readings kept" control (λ = 0.5 / 1.2 / 3) and its error-by-λ plot are gone; the demo uses the post's
  λ = 1.2 only. The station groups already show thinning in several forms. One scenario simplifies the app, the
  tables (no `lam` column) and the precompute (~13 fits, ~20 s). `thin_by_label` still takes λ.
- Supersedes 2026-10-26 "Thinning is the only operational setting". (migrated from decisions.md @ be5b4d6)

### Finding: demo errors at λ = 1.2 with the bias-corrected networks
- Joint network: regular 0.126, sparse 0.123, very sparse 0.147, long gap 0.120, dropped series 0.143.
  Before the correction: 0.152 / 0.182 / 0.191 / 0.151 / 0.173.
- On the dropped series the joint network (0.143) now beats the ±15-day mean, which scored 0.148 on 2026-10-26
  and doesn't depend on the network. That was the gap the "dropped series" backlog item was opened for; the
  ±15-day mean was not re-scored on 2026-11-25. (migrated from summary.md @ be5b4d6)

### Change: app layout
- Controls and the error table sit in a left column with the plots on the right; the error table is now a compact
  Markdown table. (commit 0b86127)

## 2026-11-20

### Experiment: GBM with the network's loss, tuned by the same look-ahead CV
- **Hypothesis:** not recorded. The setup is gradient boosting with the network's setup, loss and area > station
  hierarchy (`experiments/gbm/gbm.py`) as an alternative estimator.
- **Setup:** XGBoost multi-output trees on the network's NLL and roughness penalty. Tuned with the blog's
  look-ahead CV (`cv.py`, run 2026-11-19), which picked rough 100, depth 5, 100 rounds. Compared to the joint
  network on the blog data (`compare.py`, `scenarios.py`).
- **Result:** CV error vs the true level was 0.256 for the GBM and 0.251 for the network. On the final fit (gap
  blocks) the GBM scored PM10 0.187 and PM2.5 0.208, against the network's 0.144 and 0.161. In the blog scenarios
  the GBM is worse in every group (0.18–0.22 vs 0.14–0.16).
- **Decision:** not recorded. Not merged into the post or the pipeline. (from `experiments/gbm/results/evaluation.md`,
  `scenarios.md`; untracked)

### Experiment: GBM roughness tuned against the 31-day MA on the cleanest stations
- **Setup:** four calibration stations with the least noise around their MA (Gucheng, Tiantan, Guanyuan, Wanliu);
  eight held out. Training data is always the blog's sparse data for all 12 stations (`supervised_rough.py`).
- **Result:** picks rough 10, depth 3, 500 rounds. Held-out error is 0.1466, against 0.1925 for the CV-chosen setting
  and 0.1461 for the oracle. The same setting is still best when the calibration stations train on their dense data
  (0.1493).
- **Comparison in the blog scenarios:** this is the best estimator on observed, unobserved and other-pollutant days
  (0.141–0.142, against the joint network's 0.152–0.154 and single-target 0.145–0.147). It loses on long gaps (0.149
  vs single-target 0.144), on the very sparse station (0.153 vs 0.141) and on the dropped series (0.158 vs joint
  0.144).
- **Interpretation:** the look-ahead CV on sparse readings picks a GBM that is much too smooth for the level. Tuned
  against the MA on a few good stations, the GBM matches or beats the network wherever a station has its own data.
- **Decision:** not recorded. (from `experiments/gbm/results/supervised_rough.md`, `scenarios.md`; untracked)

### Experiment: GBM roughness set by hand to match a 30-day MA
- **Setup:** a second-difference penalty smooths like a 30-day MA at λ = 4014, which converts to rough = 2247. The
  results are checked against an exact Whittaker smoother (`manual_rough.py`).
- **Result:** held-out error 0.2228 (GBM, 1000 rounds) and 0.2036 (Whittaker, no pooling), against 0.1466 for the
  supervised rough 10. Rough 10 is equivalent to λ = 18, a half-gain period of 13 days, far rougher than a 30-day MA.
- **Decision:** Abandon by inference: the supervised setting is far better. Not recorded explicitly.
  (from `experiments/gbm/results/manual_rough.md`; untracked)

## 2026-11-02

### Change: the blog's figures are hosted on the Hub
- Figures are no longer uploaded by hand in the article editor. They were first pushed to the dataset repo by
  `publish.sh blog`, with `assets-url` in the post's front matter and `_hf-markdown.lua` rewriting the figure links
  (0bc4581; the Space publish failed on that commit, and the next run passed). The same day they moved to a folder
  per post in the public `prteek/assets` bucket (2ba6547).

### Change: publishing via the hf-publish extension
- `publish.toml` replaces `publish.sh`, and the three workflows call `hf publish`. (commit cc1f6a8)

## 2026-10-28

### Change: Space controls moved from the sidebar into a row above the plot (commit bab4ad9)
- Superseded 2026-11-25 by the left-column layout.

## 2026-10-27

### Change: the blog post replaces the paper; flat layout
- The write-up is a Hugging Face community article rendered from `blog/index.qmd` to markdown. The alphaXiv
  `paper/` is removed and every link points to the blog. The post's notes live in the root docs, and its data code
  is named for it (`BLOG_LAMBDA`, `prepare_blog_data`, `tests/test_blog_data.py`).
- Supersedes 2026-10-26 "Paper moved in; one shared library" (its library part still holds).
- No `huggingface/` folder: `blog/`, `space/`, `dataset/`, `model/` and `wait_for_space.py` sit at the root.
  (migrated from decisions.md @ dc29391, 274e409)

### Finding: the model card keeps its own copy of model.py
- A link from the model card's `model.py` to its source in this repo was added and then reverted the same day;
  reason not recorded. The card ships a copy of `sparse_panel/model.py`. (commits 3e45f11, 9a0bbd7)

## 2026-10-26

### Decision: demo design
- **Precompute, don't fit live:** the app only reads tables, so it is instant and reproducible on a free CPU Space.
  One network fit takes ~3 s; all 9 fits took ~30 s.
- **Thinning is the only operational setting:** a global Poisson mean of hours per station-day,
  λ ∈ {0.5, 1.2, 3}, where 1.2 is the post's setting.
- **Station labels are the view:** the viewer picks a group and sees every station in it: regular (4), sparse
  (2, λ × 0.4), very sparse (2, 15% of days kept), long gap (2, 90–120 day gaps), dropped series (2, one pollutant
  removed). Each degraded label gets one urban and one suburban station; labels are assigned once with seed 0.
- **Common random numbers across λ:** hour order, uniforms, day-keep draws and gap positions are fixed per cell, and
  hour counts use the inverse Poisson CDF, so a higher λ keeps a superset of a lower λ's hours.
- **Network settings from the post's CV**, not re-tuned per scenario. **±15-day mean falls back to the area.**
- **Dropped series scored on the dropped pollutant only**, because the other pollutant keeps its data and would
  flatter every estimator. The dropped label ignores the pollutant control (Dongsi lost PM2.5, Dingling PM10).
- **Predictions published as a separate HF dataset** (`prteek/sparse-panel-demo`, CC BY 4.0, derived from UCI data).
  (migrated from decisions.md @ ef168c2)

### Decision: Gradio on an HF Space
- Streamlit was chosen first. HF no longer offers a Streamlit SDK, and a Docker Space needs PRO, so the app was
  switched to Gradio, which runs natively. Supersedes the same day's "Streamlit, chosen over Gradio".
  (migrated from decisions.md @ ef168c2, 4a4df63, fe75140)

### Finding: demo errors at λ = 1.2
- Joint / single-target / ±15-day mean: regular 0.152 / 0.145 / 0.162, sparse 0.182 / 0.179 / 0.243,
  very sparse 0.191 / 0.187 / 0.460, long gap 0.151 / 0.143 / 0.171, dropped series 0.173 / 0.190 / 0.148.
- On the dropped series the ±15-day mean beats the joint network (0.148 vs 0.173), while in the post the joint
  network won (0.144 vs 0.156). Not investigated. (migrated from summary.md @ ef168c2)

### Decision: model repo without weights
- The HF model repo holds the code, the training recipe and a runnable example, but no weights, because a fitted
  network is tied to one panel's stations and dates. (commit 2d493ae)

### Decision: dataset tables are published by hand
- CI publishes the Space (and waits until it runs the new commit, restarting it once if needed), the model (after
  running the card's example) and the dataset card. The tables themselves are published by hand, so the
  predictions are exactly the ones fitted and checked locally. (commit 11d8c71)

### Change: write-up first published as an alphaXiv paper
- The Beijing write-up moved into `paper/` (prose verbatim), with a Quarto PDF build for alphaXiv. The Space,
  cards and README linked the paper instead of the blog, and the Hugging Face files sat under `huggingface/`.
  The re-rendered PDF matched the published paper word for word and number for number.
- Superseded 2026-10-27 by the Hugging Face blog post. (commits f19a249, 862cb64, 6ca077e)

### Change: app look
- Plotly's ggplot2 theme for the charts; the error table shows day counts as a row so the columns fit.
  (commits 9c63b44, fe75140)

### Change: write-up moved in, one shared library
- regression_room is being split into one repo per post. The Beijing write-up and its scripts import `sparse_panel`,
  the same package the Space, dataset build and model card use (`prep.py` → `sparse_panel.data`; `.cv`, `.interp_cv`,
  `.evaluate`).
- **Both thinnings kept:** `thin_uniform` (the post) and `thin_by_label` (the demo) answer different questions, and
  the post's numbers depend on the former's exact random sequence.
- **Station-file order pinned:** alphabetical order draws a different sample (23,218 vs 23,243 readings).
  `BLOG_STATION_ORDER` and `tests/test_blog_data.py` check it. Regenerated data matches the post's files exactly and
  every number in the post reproduced.
- **CV results tracked in `results/`**, because the CV is slow and the post reads `cv_results.csv`. **`smooth_truth`
  keeps the `n = 1` column** for CV weighting; precompute drops it (tables verified identical).
  (migrated from decisions.md @ 6ca077e, 274e409)

### Change: published
- GitHub repo (renamed to `prteek/sparse-panel-modelling`), HF dataset, model repo (code and recipe, no weights),
  and the Gradio Space on cpu-basic, checked through its API. CI workflows publish the Space, model and dataset card
  on pushes to `main`. (summary.md @ 1132e78, 4a4df63, fe75140, 7203246; commits 2d493ae, 11d8c71)

## 2026-10-09

### Decision: tune by sequential 15-day look-ahead CV
- 12 expanding folds, cutoffs every 30 days from 2016-03-20 to 2017-02-13, each validated on the next 15 days.
  Splits must be sequential, never random.
- Chosen: roughness 1e5, 30-day spacing, 100 steps. That is the edge of the grid (strongest smoothing, fewest
  steps), and the grid was not widened, by choice. CV error vs the true level is 0.251, against 0.27–0.35 for the
  trailing 30-day mean.
- Supersedes 2026-10-08 3-month-ahead CV and the random-block gap-filling CV (`sparse_panel.interp_cv`, kept but
  unused). (migrated from decisions.md @ dc29391)

### Finding: look-ahead CV ranks settings like the truth does
- The sparse-reading score and the error vs the true level have rank correlation 0.996 (chosen 0.251, best 0.250).
  The old random-block CV was close to blind: 0.725–0.769 across settings. (migrated from decisions.md @ dc29391)

### Experiment: station hold-out look-ahead CV
- **Setup:** hide one station per area for 15 days with its neighbours observed; 24 folds.
- **Result:** picks no penalty (λ = 0, 15-day spacing, 750 steps; sparse 0.743 vs 0.812 for λ = 1e5). It is closer
  to the full daily means but far from the level (31-day MA error 0.34 vs 0.17).
- **Interpretation:** it rewards tracking shared 2–3 week episodes. Hiding every station rewards only what persists
  15 days ahead, which is what a prevailing level means.
- **Decision:** Abandon; the code was deleted. (migrated from decisions.md @ dc29391)

### Decision: post written around single-target ≥ joint
- Single-target is slightly better wherever a pollutant has its own data (gap blocks PM10 0.135 vs 0.144, PM2.5
  0.148 vs 0.161). The joint network wins only on a fully dropped series (0.144 vs 0.182, area average 0.156).
  Dense days: ±15-day mean 0.153 vs joint 0.154. Long gaps: joint 0.156 / single-target 0.144 / ±15-day mean
  0.292. Very sparse station: 0.152 / 0.141 / 0.496.
- All estimators improved over the 2026-10-08 settings: joint gap blocks went from 0.166 / 0.168 to 0.144 / 0.161.
  (migrated from decisions.md, summary.md @ dc29391; paper/notes/summary.md @ 6ca077e)

## 2026-10-08

### Decision: data setup
- **Daily station level:** hourly data is 98% complete. Daily means keep realistic noise (daily log PM2.5 sd 0.90
  vs 0.32 monthly).
- **Deliberate thinning:** Poisson(1.2) hours per station-day and pollutant, plus 2 gaps of 20–60 days per station
  and pollutant. That leaves both pollutants on 44% of days, one on 45%, and 1.7 hours per observed day. The full
  data is the ground truth.
- **Raw values kept:** 999 caps, and hours with PM2.5 > PM10 (5%), stay in.
- **Area grouping:** 8 urban-core and 4 suburban stations.
- **True level:** 31-day centred mean of log full-data daily means. The ±15-day baseline uses the same window
  shape, which favours it on densely observed days. (migrated from decisions.md @ dc29391)

### Decision: method
- Same principles as the price prototype: two heads (log PM2.5, log PM10), masked missing targets, Gaussian NLL
  with variance σ²/n + τ², smooth time bumps, a roughness penalty on every station's full series, and small station
  offsets. Area embeddings are initialised small (std 0.1).
- Metric: hour-weighted mean absolute log error, because MAPE is unstable for values from 2 to 999.
  (migrated from decisions.md @ dc29391)

### Experiment: first tuning and evaluation
- 3-month-ahead time-series CV (5 folds): best 0.906 vs trailing mean 0.929, dominated by weather.
- Gap-filling CV (12 settings × 3 splits): best roughness 100, 15-day spacing, 300 steps; 0.188 vs the true level.
- Final evaluation, gap blocks: joint 0.166 / 0.168, single-target 0.209 / 0.193, ±15-day mean 0.384 / 0.401.
- **Decision:** Modify. Both CVs were superseded on 2026-10-09. (migrated from todolist.txt archive)

### Finding: downward bias from logging few-hour means
- The joint network sits −0.13 log below the true level for both pollutants (−0.11 with the 2026-10-09 settings).
  The textbook lognormal shift (+½σ²) overshoots to +0.14. Left uncorrected until 2026-11-25. The options noted
  then were to model hour-level log values directly or to estimate the correction from n; the second was built.
  (migrated from decisions.md @ dc29391)
