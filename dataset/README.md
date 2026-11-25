---
license: cc-by-4.0
pretty_name: Sparse panel demo (Beijing air quality)
tags:
  - time-series
  - air-quality
  - missing-data
  - smoothing
size_categories:
  - 100K<n<1M
configs:
  - config_name: predictions
    data_files: predictions.parquet
  - config_name: readings
    data_files: readings.parquet
  - config_name: truth
    data_files: truth.parquet
  - config_name: gaps
    data_files: gaps.parquet
  - config_name: labels
    data_files: labels.parquet
  - config_name: metrics
    data_files: metrics.parquet
  - config_name: full_fit
    data_files: full_fit.parquet
  - config_name: bands
    data_files: bands.parquet
---

# Sparse panel demo (Beijing air quality)

Precomputed scenarios behind the [sparse-panel-demo Space](https://huggingface.co/spaces/prteek/sparse-panel-demo) (code: [GitHub](https://github.com/prteek/sparse-panel-modelling)), which accompanies the blog post [Smooth Levels from Sparse, Gappy Panels](https://huggingface.co/blog/prteek/sparse-panel-modelling).

Daily PM2.5 and PM10 at 12 Beijing monitoring stations (March 2013 – February 2017) are thinned to a few hourly readings a day, with gaps, and three estimators try to recover the slow underlying level:

- **joint**: a small network modelling both pollutants together (area embedding + station offset, Gaussian time bumps, curvature penalty), as the mean of a 10-member bootstrap ensemble with a 95% confidence band;
- **single-target**: the same network fitted to one pollutant at a time;
- **±15-day mean**: hour-weighted mean of the readings within 15 days, falling back to the station's area where it has none.

Both networks correct the low bias of logging a mean of few hours (the post's "Confidence bands" section).

The benchmark ("truth") is the centred 31-day moving average of the full daily means, on the log scale.

The joint network's **band** is for its own level, not for the 31-day MA: it shows how far the curve fitted to the sparse readings may be from the curve the same network draws through the full data (`full_fit`). Its width factor K is set per `lam` so that 95% of the regular stations' days are inside; the other labels check it.

## Scenarios

One global setting, `lam`: the Poisson mean number of hourly readings kept per station-day and pollutant (0.5, 1.2, 3.0). Each station also has a fixed **label** that degrades it relative to `lam`:

| label | stations | treatment |
|---|---|---|
| regular | 4 | Poisson(`lam`) hours, two 20–60 day gaps per pollutant |
| sparse | 2 | Poisson(0.4 × `lam`) hours, same gaps |
| very sparse | 2 | as regular, then 15% of observed days kept |
| long gap | 2 | as regular, but the gaps are 90–120 days |
| dropped series | 2 | one pollutant removed entirely (`dropped` column) |

Random draws are fixed per cell across scenarios, so a higher `lam` keeps a superset of a lower one's hours and gaps sit in the same place.

## Files

| file | rows | columns |
|---|---|---|
| `labels.parquet` | 12 | station, label, area, dropped |
| `truth.parquet` | 35,064 | station, pollutant, date, value (31-day MA, µg/m³) |
| `readings.parquet` | 46,927 | station, date, pollutant, value (daily mean of kept hours), n (hours kept), lam |
| `gaps.parquet` | 2,454 | station, pollutant, date (days inside a gap block; same for every `lam`) |
| `predictions.parquet` | 315,576 | station, date, pollutant, pred, lower, upper, lam, estimator (`lower`, `upper`: the joint network's 95% band; empty for the others) |
| `metrics.parquet` | 315 | lam, label, pollutant, estimator, day_type, days, error, bias |
| `full_fit.parquet` | 35,064 | station, date, pollutant, value (the joint network fitted on the full data: the band's known answer) |
| `bands.parquet` | 105 | lam, label, pollutant, day_type, days, coverage (share of days `full_fit` is inside the band), half_width (median, log units) |

`error` is the mean absolute log error against the 31-day MA (0.15 ≈ 15%), `bias` the mean log error. `day_type` is `all`, `observed` (a reading that day), `unobserved` (no reading, outside the gaps) or `gap`. For the `dropped series` label, `pollutant` is `dropped` and only the dropped series is scored. `meta.json` records the network settings (from look-ahead CV in the blog post: curvature penalty 1e5, 30-day bump spacing, 100 steps, bias correction on) and the band's K per `lam`.

Reproduce with `uv run python dataset/precompute.py` in the GitHub repo (~1 min on a laptop CPU).

## Source and license

Derived from the **Beijing Multi-Site Air Quality** dataset (Song Chen, 2017), UCI Machine Learning Repository, [doi:10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G), licensed CC BY 4.0. This derived dataset is released under the same license. Changes: daily aggregation, thinning to sparse readings, gap removal, and model predictions and confidence bands as described above.
