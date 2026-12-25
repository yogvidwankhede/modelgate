"""Drift detectors over one numeric signal: a feature, a model score or a per-request loss.

Each detector is fitted on a reference sample and then fed windows. `update` returns a score that
is larger when the window looks less like the reference. Thresholds are deliberately separate:
they depend on window and reference size, so calibrate them (see `calibrate`) instead of reusing
folklore such as PSI 0.1 and 0.25.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np


class Detector(Protocol):
    def update(self, window: np.ndarray) -> float: ...


def _clean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("need a non-empty 1-D array of finite numbers")
    return x


class PSI:
    """Population stability index on reference quantile bins."""

    def __init__(self, reference: np.ndarray, bins: int = 10):
        reference = _clean(reference)
        self.edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
        self.expected = self._share(reference)

    def _share(self, x: np.ndarray) -> np.ndarray:
        counts = np.bincount(np.searchsorted(self.edges, x, side="right"), minlength=len(self.edges) + 1)
        return np.clip(counts / x.size, 1e-6, None)

    def update(self, window: np.ndarray) -> float:
        actual = self._share(_clean(window))
        return float(np.sum((actual - self.expected) * np.log(actual / self.expected)))


class KolmogorovSmirnov:
    """Largest gap between the reference and window empirical CDFs."""

    def __init__(self, reference: np.ndarray):
        self.ref = np.sort(_clean(reference))

    def update(self, window: np.ndarray) -> float:
        w = np.sort(_clean(window))
        at = np.concatenate([self.ref, w])
        gap = np.searchsorted(self.ref, at, side="right") / self.ref.size
        gap -= np.searchsorted(w, at, side="right") / w.size
        return float(np.abs(gap).max())


class Wasserstein:
    """Earth mover's distance in units of the reference standard deviation."""

    def __init__(self, reference: np.ndarray):
        self.ref = np.sort(_clean(reference))
        self.scale = float(self.ref.std()) or 1.0

    def update(self, window: np.ndarray) -> float:
        w = np.sort(_clean(window))
        at = np.sort(np.concatenate([self.ref, w]))
        gap = np.searchsorted(self.ref, at[:-1], side="right") / self.ref.size
        gap -= np.searchsorted(w, at[:-1], side="right") / w.size
        return float(np.sum(np.abs(gap) * np.diff(at)) / self.scale)


class _MeanZ:
    """Standardised window mean; the input to the sequential charts."""

    def __init__(self, reference: np.ndarray):
        ref = _clean(reference)
        self.mu, self.sigma = float(ref.mean()), float(ref.std()) or 1.0

    def z(self, window: np.ndarray) -> float:
        w = _clean(window)
        return float((w.mean() - self.mu) / (self.sigma / np.sqrt(w.size)))


class MeanShift(_MeanZ):
    """Shewhart chart: each window judged on its own."""

    def update(self, window: np.ndarray) -> float:
        return abs(self.z(window))


class CUSUM(_MeanZ):
    """Two-sided CUSUM (Page, 1954). Accumulates small persistent shifts of the mean."""

    def __init__(self, reference: np.ndarray, slack: float = 0.5):
        super().__init__(reference)
        self.slack, self.up, self.down = slack, 0.0, 0.0

    def update(self, window: np.ndarray) -> float:
        z = self.z(window)
        self.up = max(0.0, self.up + z - self.slack)
        self.down = max(0.0, self.down - z - self.slack)
        return max(self.up, self.down)


class EWMA(_MeanZ):
    """Exponentially weighted moving average chart (Roberts, 1959)."""

    def __init__(self, reference: np.ndarray, weight: float = 0.2):
        super().__init__(reference)
        self.weight, self.state = weight, 0.0

    def update(self, window: np.ndarray) -> float:
        self.state = (1 - self.weight) * self.state + self.weight * self.z(window)
        return abs(self.state)


DETECTORS: dict[str, Callable[[np.ndarray], Detector]] = {
    "psi": PSI,
    "ks": KolmogorovSmirnov,
    "wasserstein": Wasserstein,
    "mean_shift": MeanShift,
    "cusum": CUSUM,
    "ewma": EWMA,
}


def calibrate(
    name: str,
    reference: np.ndarray,
    window_size: int,
    horizon: int = 100,
    false_alarm_rate: float = 0.05,
    runs: int = 200,
    seed: int = 0,
    resample_reference: bool = True,
) -> float:
    """Threshold with about `false_alarm_rate` chance of any alarm over `horizon` stable windows.

    Each run is a nested bootstrap: a new reference is resampled to fit the detector, and the
    windows come from the original one. That carries the reference's own sampling noise into the
    threshold. Without it (`resample_reference=False`, kept for comparison) the charts that
    accumulate, CUSUM and EWMA, alarm far more often than asked. Assumes independent rows; the
    achieved rates are in the README.
    """
    reference = _clean(reference)
    rng = np.random.default_rng(seed)
    peaks = []
    for _ in range(runs):
        fit_on = rng.choice(reference, reference.size) if resample_reference else reference
        detector = DETECTORS[name](fit_on)
        peaks.append(max(detector.update(rng.choice(reference, window_size)) for _ in range(horizon)))
    return float(np.quantile(peaks, 1 - false_alarm_rate))
