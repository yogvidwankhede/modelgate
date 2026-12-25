import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score

from modelgate.stats import confidence_sequence, delong, ece, ece_delta_interval, log_losses, mean_interval


def _paired(n=800, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    a = np.round(rng.normal(y * 1.0, 1.0), 1)  # rounding creates ties
    b = np.round(a + rng.normal(y * 0.3, 0.7), 1)
    return y, a, b


def test_delong_auc_matches_sklearn_with_ties():
    y, a, b = _paired()
    got = delong(y, np.stack([a, b])).auc
    assert got == pytest.approx([roc_auc_score(y, a), roc_auc_score(y, b)])


def test_delong_variance_of_difference_matches_paired_bootstrap():
    y, a, b = _paired()
    d = delong(y, np.stack([a, b]))
    analytic = d.cov[0, 0] + d.cov[1, 1] - 2 * d.cov[0, 1]
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(1500):
        i = rng.integers(0, len(y), len(y))
        draws.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    assert analytic == pytest.approx(np.var(draws, ddof=1), rel=0.15)


def test_delong_needs_both_classes():
    with pytest.raises(ValueError):
        delong(np.ones(10, int), np.arange(10.0))


def test_log_losses_match_sklearn_and_are_bounded():
    y = np.array([0, 1, 1])
    p = np.array([0.2, 0.7, 0.9])
    assert log_losses(y, p).mean() == pytest.approx(log_loss(y, p))
    assert np.isfinite(log_losses(np.array([1]), np.array([0.0]))).all()


def test_mean_interval_covers_about_as_often_as_claimed():
    rng = np.random.default_rng(0)
    misses = sum(mean_interval(rng.normal(size=400), 0.05).lower > 0 for _ in range(4000))
    assert 0.04 < misses / 4000 < 0.062


def test_ece_is_zero_for_perfect_predictions_and_interval_brackets_estimate():
    y = np.array([0, 1] * 500)
    assert ece(y, y.astype(float)) == pytest.approx(0)
    ci = ece_delta_interval(y, np.full(1000, 0.8), np.full(1000, 0.5), 0.025, 200)
    assert ci.lower <= ci.estimate <= ci.upper
    assert ci.estimate == pytest.approx(0.3, abs=0.02)


def test_confidence_sequence_is_wider_than_fixed_and_shrinks():
    fixed = 1.96 / np.sqrt(1000)
    wide = confidence_sequence(1000, 0.0, 1.0, 0.025).upper
    assert fixed < wide < 3 * fixed
    assert confidence_sequence(100_000, 0.0, 1.0, 0.025).upper < wide
    assert confidence_sequence(1, 0.0, 1.0, 0.025).upper == np.inf
