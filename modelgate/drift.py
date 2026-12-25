"""Population stability index between a training sample and live data."""
import numpy as np


def psi(expected, actual, bins=10):
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if expected.size == 0 or actual.size == 0:
        raise ValueError("empty sample")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))

    def share(x):
        counts = np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1)
        return np.clip(counts / x.size, 1e-6, None)

    e, a = share(expected), share(actual)
    return float(np.sum((a - e) * np.log(a / e)))


def level(value):
    """Conventional PSI bands."""
    return "stable" if value < 0.1 else "moderate" if value < 0.25 else "major"
