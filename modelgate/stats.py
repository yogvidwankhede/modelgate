"""Paired interval estimates used by the offline gates and the online canary guard."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

EPS = 1e-4  # probability clip; bounds one example's log loss at about 9.2


def log_losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


@dataclass(frozen=True)
class DeLong:
    auc: np.ndarray  # one AUC per model
    cov: np.ndarray  # covariance matrix of those AUCs
    influence: np.ndarray  # (n_models, n_rows): each row's pull on each AUC, in the order given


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
    auc = v10.mean(axis=1)
    influence = np.empty_like(scores)
    influence[:, y == 1] = (v10 - auc[:, None]) * (scores.shape[1] / m)
    influence[:, y == 0] = (v01 - auc[:, None]) * (scores.shape[1] / n)
    return DeLong(auc, cov, influence)


@dataclass(frozen=True)
class Interval:
    """Estimate with a lower and an upper one-sided confidence bound, each at level 1 - alpha."""

    estimate: float
    lower: float
    upper: float


def quantile(alpha: float, df: float = np.inf) -> float:
    """One-sided critical value: Student t, or the normal when `df` is infinite."""
    return float(norm.ppf(1 - alpha) if np.isinf(df) else student_t.ppf(1 - alpha, df))


def normal_interval(estimate: float, se: float, alpha: float, df: float = np.inf) -> Interval:
    half = quantile(alpha, df) * se
    return Interval(estimate, estimate - half, estimate + half)


def auto_block(d: np.ndarray) -> int:
    """Block length for the circular block bootstrap of a mean.

    Politis and White (2004), with the correction of Patton, Politis and White (2009).
    """
    x = np.asarray(d, dtype=float)
    n = x.size
    x = x - x.mean()
    k_n = max(5, int(np.ceil(np.sqrt(np.log10(n)))))
    m_max = int(np.ceil(np.sqrt(n))) + k_n
    r = np.array([x[: n - k] @ x[k:] / n for k in range(min(m_max + k_n, n - 1) + 1)])
    if r[0] <= 0:
        return 1
    small = np.abs(r[1:] / r[0]) < 2 * np.sqrt(np.log10(n) / n)
    runs = (m for m in range(len(small) - k_n + 1) if small[m : m + k_n].all())
    first = next(runs, None)
    large = np.flatnonzero(~small)
    m_hat = first if first is not None else (int(large[-1]) + 1 if large.size else 1)
    window = min(2 * max(m_hat, 1), m_max, len(r) - 1)
    k = np.arange(1, window + 1)
    taper = np.minimum(1.0, 2 * (1 - k / window))  # flat-top lag window
    spectrum = r[0] + 2 * (taper * r[k]).sum()
    slope = 2 * (taper * k * r[k]).sum()
    if spectrum <= 0:
        return 1
    block = (2 * slope**2 / (4 / 3 * spectrum**2)) ** (1 / 3) * n ** (1 / 3)
    return int(np.ceil(np.clip(block, 1, np.ceil(min(3 * np.sqrt(n), n / 3)))))


def block_length(d: np.ndarray, block: int | str) -> int:
    """Resolve a requested block length ("auto" or a row count) against the data."""
    length = auto_block(d) if block == "auto" else int(block)
    return min(max(length, 1), len(d) // 2)


def standard_error(d: np.ndarray, block: int | str = 0) -> tuple[float, float]:
    """Standard error of the mean of `d`, and the degrees of freedom to use with it.

    `block` = 0 treats rows as independent. Otherwise `d` must be in time order, and the variance
    is that of the circular block bootstrap with blocks of that many rows, computed exactly
    rather than by resampling: every block of consecutive rows, wrapping at the end.
    """
    d = np.asarray(d, dtype=float)
    if d.size < 2:
        raise ValueError("need at least two rows")
    if block == 0:
        return float(d.std(ddof=1) / np.sqrt(d.size)), np.inf
    n, length = d.size, block_length(d, block)
    x = d - d.mean()
    total = np.concatenate([[0.0], np.cumsum(np.concatenate([x, x[: length - 1]]))])
    block_means = (total[length:] - total[:-length]) / length
    return float(np.sqrt(length * np.mean(block_means**2) / n)), max(n / length - 1, 1.0)


def mean_interval(d: np.ndarray, alpha: float, block: int | str = 0) -> Interval:
    """Interval for the mean of paired per-row differences; see `standard_error` for `block`."""
    se, df = standard_error(d, block)
    return normal_interval(float(np.mean(d)), se, alpha, df)


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-mass bins of the predicted probability."""
    order = np.argsort(p, kind="stable")
    return float(sum(abs(y[i].mean() - p[i].mean()) * len(i) for i in np.array_split(order, bins) if len(i))
                 / len(y))


def ece_delta_interval(
    y: np.ndarray, p_new: np.ndarray, p_old: np.ndarray, alpha: float, resamples: int, seed: int = 0,
    block: int = 0,
) -> Interval:
    """Interval for ECE(new) - ECE(old) with a paired bootstrap standard error.

    ECE has no simple analytic variance. Only the bootstrap's spread is used, not its quantiles:
    resampling adds noise inside each bin, which inflates ECE and shifts the whole bootstrap
    distribution away from the estimate. With `block` above 1 the rows must be in time order and
    whole circular blocks of that many rows are resampled.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(resamples)
    for b in range(resamples):
        if block > 1:
            starts = rng.integers(0, n, -(-n // block))
            i = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        else:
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
