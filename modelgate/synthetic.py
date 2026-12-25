"""Synthetic binary-classification data. Nothing here describes a real population."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .models import EvalSet, LinearModel

# x0_if_b repeats x0 inside segment "b" and is zero elsewhere. It has no true effect.
FEATURES = ("x0", "x1", "x2", "x3", "x0_if_b")
WEIGHTS = np.array([1.2, -0.8, 0.5, 0.0, 0.0])


def data(seed: int, n: int = 20_000, shift: float = 0.0) -> EvalSet:
    """Rows fall in segment "a" (80%) or "b". `shift` moves the mean of x0."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 5))
    x[:, 0] += shift
    segment = np.where(rng.random(n) < 0.8, "a", "b")
    x[:, 4] = np.where(segment == "b", x[:, 0], 0.0)
    y = (rng.random(n) < 1 / (1 + np.exp(-(x @ WEIGHTS)))).astype(int)
    return EvalSet(FEATURES, x, y, {"segment": segment})


def train(train_set: EvalSet, features: tuple[str, ...] = FEATURES) -> LinearModel:
    x = train_set.columns(features)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    fit = LogisticRegression().fit((x - mean) / scale, train_set.y)
    return LinearModel(features, mean, scale, fit.coef_[0], float(fit.intercept_[0]))
