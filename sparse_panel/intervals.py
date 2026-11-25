"""Confidence bands for the level from a bootstrap ensemble (blog post section "Confidence bands"; the experiment
behind it is experiments/intervals/).

The level is the network's own smooth curve. The band says how far the curve fitted to the sparse data may be from
the curve the same network would draw through the full data, given which readings happened to be kept:

1. Ensemble: MEMBERS fits from scratch, each with its own seed and its own Exp(1) weight on every row (station x day)
   in the NLL (a Bayesian bootstrap). Run with the Jensen correction on (cfg["jensen"]), so that the level is that of
   full-day means and not biased low.
2. Estimate = ensemble mean of the log level; spread = the members' standard deviation.
3. Band = mean +- z K spread, with K set where the answer is known (`calibrate_k`): the same network fitted on the
   full data. Weights and seeds miss some of the error (the members share the network and its settings), so K > 1.
"""
from multiprocessing import get_context
from statistics import NormalDist

import numpy as np
import pandas as pd
import torch

from sparse_panel.model import KEY, fit, predict

MEMBERS = 10
CELL = KEY + ["pollutant"]


def bootstrap_weights(n_rows: int, seed: int) -> torch.Tensor:
    """One Exp(1) weight per row: a Bayesian bootstrap of the station-days."""
    return torch.tensor(np.random.default_rng([seed, 7]).exponential(size=n_rows), dtype=torch.float32)


def _member(job):
    enc, w, cfg, steps, seed = job
    torch.set_num_threads(1)
    model = fit(enc, w, {**cfg, "seed": seed}, steps, weights=bootstrap_weights(len(w), seed))
    p = predict(model, enc, enc.grid())
    return p[CELL], np.log(p["pred"].to_numpy())


def ensemble(enc, w, cfg, steps, members: int = MEMBERS, workers: int = 6) -> pd.DataFrame:
    """station, date, pollutant, log_mean, log_sd over every cell of the grid, from `members` bootstrap fits."""
    jobs = [(enc, w, cfg, steps, seed) for seed in range(1, members + 1)]
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            res = pool.map(_member, jobs)
    else:
        res = [_member(j) for j in jobs]
    logs = np.stack([lg for _, lg in res])
    return res[0][0].assign(log_mean=logs.mean(0), log_sd=logs.std(0, ddof=1))


def z(level: float) -> float:
    return NormalDist().inv_cdf(0.5 + level / 2)


def calibrate_k(log_error: np.ndarray, log_sd: np.ndarray, level: float = 0.95) -> float:
    """The K that puts a share `level` of the errors (ensemble mean - known level, log units) inside the band."""
    return float(np.quantile(np.abs(log_error) / (z(level) * log_sd), level))


def bands(ens: pd.DataFrame, k: float, level: float = 0.95) -> pd.DataFrame:
    """Adds pred, lower, upper (original units) to an ensemble table."""
    hw = z(level) * k * ens["log_sd"]
    return ens.assign(pred=np.exp(ens["log_mean"]), lower=np.exp(ens["log_mean"] - hw),
                      upper=np.exp(ens["log_mean"] + hw))
