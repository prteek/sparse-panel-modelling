"""Fit every scenario offline and write the tables the app reads.

One scenario per global thinning level (LAMBDAS). In each, stations are thinned according to their label
(sparse_panel.data), and three estimators are fitted: the joint network, one single-target network per pollutant,
and the ±15-day mean. Everything is scored against the 31-day MA of the full data.

Both networks use the Jensen correction (cfg["jensen"], see the blog post's "Confidence bands" section). The joint
network is the mean of a bootstrap ensemble (sparse_panel.intervals) and carries a 95% band, whose K is set per
scenario so that 95% of the regular stations' days fall inside it, against the joint network fitted on the full data
(the band's known answer). Every other station checks it.

Writes to outputs/:
  labels.parquet       station, area, label, dropped
  truth.parquet        station, pollutant, date, value          (31-day MA of the full data)
  readings.parquet     lam, station, pollutant, date, value, n  (the sparse data each scenario sees)
  gaps.parquet         station, pollutant, date                 (gap blocks; the same in every scenario)
  predictions.parquet  lam, estimator, station, pollutant, date, pred, lower, upper
                       (lower, upper: the joint network's 95% band; empty for the other estimators)
  full_fit.parquet     station, pollutant, date, value          (joint network fitted on the full data)
  bands.parquet        lam, label, pollutant, day_type, days, coverage, half_width
                       (share of days the 95% band covers full_fit; median half-width, log units)
  metrics.parquet      lam, label, pollutant, estimator, day_type, days, error, bias
                       (day_type: all / observed / unobserved / gap; for 'dropped series' pollutant is 'dropped')
  meta.json            settings used

Run: uv run python dataset/precompute.py
"""
import json

import numpy as np
import pandas as pd
import torch

from sparse_panel.baselines import KEY, moving_average, smooth_truth
from sparse_panel.data import AREA, SEED, assign_labels, daily, download, load_hourly, thin_by_label
from sparse_panel.intervals import bands, calibrate_k, ensemble, z
from sparse_panel.model import TARGETS, Encoding, fit, predict
from sparse_panel.paths import OUTPUTS

LAMBDAS = [0.5, 1.2, 3.0]
# Settings chosen by look-ahead CV in the blog post
CFG = dict(rough=1e5, spacing=30, lr=5e-3, hidden=64, weight_decay=1e-4, station_l2=1e-3, schedule=1000, seed=0,
           jensen=True)
STEPS = 100
LEVEL = 0.95


def day_types(cells: pd.DataFrame, readings: pd.DataFrame, gaps: pd.DataFrame) -> pd.Series:
    c = cells.merge(readings[KEY].assign(obs=True), on=KEY, how="left").merge(
        gaps.assign(gap=True), on=KEY, how="left")
    return pd.Series(np.select([c["obs"].notna(), c["gap"].notna()], ["observed", "gap"], "unobserved"),
                     index=cells.index)


def by_label(r: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Adds label; a 'dropped series' station keeps only its dropped pollutant (the other one keeps its data),
    relabelled 'dropped'."""
    r = r.merge(labels[["station", "label", "dropped"]], on="station")
    dropped = r["label"] == "dropped series"
    r = r[~dropped | (r["pollutant"] == r["dropped"])].copy()
    r.loc[r["label"] == "dropped series", "pollutant"] = "dropped"
    return r


def score(pred: pd.DataFrame, truth: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    r = by_label(pred.merge(truth, on=KEY), labels)
    r["e"] = np.log(r["pred"]) - np.log(r["value"])
    r = r.dropna(subset=["e"])
    rows = []
    for day_type, d in [("all", r), *r.groupby("day_type")]:
        g = d.groupby(["lam", "label", "pollutant", "estimator"])["e"]
        rows.append(pd.DataFrame({"days": g.size(), "error": g.apply(lambda e: e.abs().mean()), "bias": g.mean()})
                    .reset_index().assign(day_type=day_type))
    return pd.concat(rows, ignore_index=True)


def score_bands(joint: pd.DataFrame, target: pd.DataFrame, labels: pd.DataFrame, k: float) -> pd.DataFrame:
    """Coverage of the 95% band (share of days the full-data fit is inside) and its median half-width (log)."""
    r = by_label(joint.merge(target.rename(columns={"value": "target"}), on=KEY), labels)
    r["in"] = (r["target"] >= r["lower"]) & (r["target"] <= r["upper"])
    r["hw"] = z(LEVEL) * k * r["log_sd"]
    rows = []
    for day_type, d in [("all", r), *r.groupby("day_type")]:
        g = d.groupby(["lam", "label", "pollutant"])
        rows.append(pd.DataFrame({"days": g.size(), "coverage": g["in"].mean(), "half_width": g["hw"].median()})
                    .reset_index().assign(day_type=day_type))
    return pd.concat(rows, ignore_index=True)


def main():
    torch.set_num_threads(6)
    out = OUTPUTS
    out.mkdir(exist_ok=True)
    hourly = load_hourly(download())
    full = daily(hourly)
    truth = smooth_truth(full).drop(columns="n")
    labels = assign_labels(SEED)
    print(labels.to_string(index=False))
    regular = labels.loc[labels["label"] == "regular", "station"]

    # the band's known answer: the joint network on the full data
    enc_full = Encoding.fit(full, end=full["date"].max())
    target = predict(fit(enc_full, enc_full.wide(full), CFG, STEPS), enc_full, enc_full.grid()).rename(
        columns={"pred": "value"})

    readings, preds, band_scores, ks, gaps = [], [], [], {}, None
    for lam in LAMBDAS:
        sparse, gaps = thin_by_label(hourly, lam, labels, SEED)
        enc = Encoding.fit(sparse, end=full["date"].max())
        w, grid = enc.wide(sparse), enc.grid()
        cells = grid.merge(pd.DataFrame({"pollutant": TARGETS}), how="cross")
        ens = ensemble(enc, w, CFG, STEPS)
        cal = ens[ens["station"].isin(regular)].merge(target, on=KEY)
        k = ks[lam] = calibrate_k(cal["log_mean"] - np.log(cal["value"]), cal["log_sd"], LEVEL)
        joint = bands(ens, k, LEVEL)
        est = {
            "joint": joint,
            "single-target": pd.concat([predict(fit(enc, w, CFG, STEPS, use=[t]), enc, grid).query("pollutant == @t")
                                        for t in TARGETS]),
            "±15-day mean": moving_average(sparse, cells, AREA),
        }
        types = cells.assign(day_type=day_types(cells, sparse, gaps))
        for name, p in est.items():
            cols = KEY + ["pred"] + (["lower", "upper"] if name == "joint" else [])
            preds.append(p[cols].merge(types, on=KEY).assign(lam=lam, estimator=name))
        band_scores.append(score_bands(joint.merge(types, on=KEY).assign(lam=lam), target, labels, k))
        readings.append(sparse.drop(columns="area").assign(lam=lam))
        print(f"lam={lam}: {len(sparse):,} readings, K = {k:.2f}")

    preds = pd.concat(preds, ignore_index=True)
    metrics = score(preds, truth, labels)
    preds = preds.drop(columns="day_type")

    labels.to_parquet(out / "labels.parquet", index=False)
    truth.to_parquet(out / "truth.parquet", index=False)
    pd.concat(readings, ignore_index=True).to_parquet(out / "readings.parquet", index=False)
    gaps.to_parquet(out / "gaps.parquet", index=False)
    preds.to_parquet(out / "predictions.parquet", index=False)
    metrics.to_parquet(out / "metrics.parquet", index=False)
    target.to_parquet(out / "full_fit.parquet", index=False)
    band_scores = pd.concat(band_scores, ignore_index=True)
    band_scores.to_parquet(out / "bands.parquet", index=False)
    (out / "meta.json").write_text(json.dumps(
        dict(lambdas=LAMBDAS, cfg=CFG, steps=STEPS, seed=SEED, band_level=LEVEL, band_k=ks,
             created=pd.Timestamp.now().isoformat(timespec="seconds")),
        indent=2))

    summary = metrics[metrics["day_type"] == "all"].pivot_table(
        index=["lam", "label"], columns="estimator", values="error").round(3)
    print(summary.to_string())
    print(band_scores[band_scores["day_type"] == "all"].pivot_table(
        index=["lam", "label"], values=["coverage", "half_width"]).round(3).to_string())


if __name__ == "__main__":
    main()
