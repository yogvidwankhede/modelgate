"""Paired interval estimates used by the offline gates and the online canary guard."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata

EPS = 1e-4  # probability clip; bounds one example's log loss at about 9.2


def log_losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


@dataclass(frozen=True)
class DeLong:
    auc: np.ndarray  # one AUC per model
    cov: np.ndarray  # covariance matrix of those AUCs


def delong(y: np.ndarray, scores: np.ndarray) -> DeLong:
    """DeLong, DeLong and Clarke-Pearson (1988), with the midrank algorithm of Sun and Xu (2014).

    `scores` is (n_models, n_rows), all scored on the same rows, which is what makes the
    covariance between models usable.
    """
    y = np.asarray(y)
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    if m < 2 or n < 2:
        raise ValueError("DeLong needs at least two examples of each class")
    ranks = rankdata(np.concatenate([pos, neg], axis=1), axis=1)
    v10 = (ranks[:, :m] - rankdata(pos, axis=1)) / n
    v01 = 1.0 - (ranks[:, m:] - rankdata(neg, axis=1)) / m
    cov = np.atleast_2d(np.cov(v10)) / m + np.atleast_2d(np.cov(v01)) / n
    return DeLong(v10.mean(axis=1), cov)


@dataclass(frozen=True)
class Interval:
    """Estimate with a lower and an upper one-sided confidence bound, each at level 1 - alpha."""

    estimate: float
    lower: float
    upper: float


def normal_interval(estimate: float, se: float, alpha: float) -> Interval:
    half = float(norm.ppf(1 - alpha)) * se
    return Interval(estimate, estimate - half, estimate + half)


def mean_interval(d: np.ndarray, alpha: float) -> Interval:
    """Normal interval for the mean of paired per-row differences."""
    d = np.asarray(d, dtype=float)
    if d.size < 2:
        raise ValueError("need at least two rows")
    return normal_interval(float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size)), alpha)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-mass bins of the predicted probability."""
    order = np.argsort(p, kind="stable")
    return float(sum(abs(y[i].mean() - p[i].mean()) * len(i) for i in np.array_split(order, bins) if len(i))
                 / len(y))


def ece_delta_interval(
    y: np.ndarray, p_new: np.ndarray, p_old: np.ndarray, alpha: float, resamples: int, seed: int = 0
) -> Interval:
    """Interval for ECE(new) - ECE(old) with a paired bootstrap standard error.

    ECE has no simple analytic variance. Only the bootstrap's spread is used, not its quantiles:
    resampling adds noise inside each bin, which inflates ECE and shifts the whole bootstrap
    distribution away from the estimate.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(resamples)
    for b in range(resamples):
        i = rng.integers(0, n, n)
        deltas[b] = ece(y[i], p_new[i]) - ece(y[i], p_old[i])
    return normal_interval(ece(y, p_new) - ece(y, p_old), float(deltas.std(ddof=1)), alpha)


def confidence_sequence(n: int, mean: float, var: float, alpha: float, n_opt: int = 2000) -> Interval:
    """Time-uniform interval for a running mean: the normal-mixture boundary.

    Unlike a fixed-sample interval it can be checked after every observation. With an estimated
    variance the guarantee is asymptotic (Waudby-Smith et al., "Time-uniform central limit
    theory"); studies/sequential_study.py measures what that means at the sizes used here.
    Each side has level `alpha`. `n_opt` is roughly where the boundary is tightest.
    """
    if n < 2 or var <= 0:
        return Interval(mean, -np.inf, np.inf)
    rho = n_opt / (2 * np.log(1 / (2 * alpha)) + np.log1p(2 * np.log(1 / (2 * alpha))))
    radius = float(np.sqrt(var * (n + rho) * np.log((n + rho) / (rho * (2 * alpha) ** 2))) / n)
    return Interval(mean, mean - radius, mean + radius)
