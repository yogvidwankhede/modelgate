import numpy as np
import pytest
from scipy.stats import ks_2samp, wasserstein_distance

from modelgate.drift import CUSUM, DETECTORS, KolmogorovSmirnov, Wasserstein, calibrate


def test_ks_and_wasserstein_match_scipy():
    rng = np.random.default_rng(0)
    ref, win = np.round(rng.normal(size=500), 1), np.round(rng.normal(0.3, 1.4, size=300), 1)
    assert KolmogorovSmirnov(ref).update(win) == pytest.approx(ks_2samp(ref, win).statistic)
    assert Wasserstein(ref).update(win) == pytest.approx(wasserstein_distance(ref, win) / ref.std())


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_calibrated_detector_sees_a_large_shift_and_rarely_fires_otherwise(name):
    rng = np.random.default_rng(1)
    ref = rng.normal(size=5000)
    threshold = calibrate(name, ref, window_size=500, horizon=20, runs=100)
    detector = DETECTORS[name](ref)
    quiet = [detector.update(rng.normal(size=500)) for _ in range(3)]
    assert max(quiet) <= threshold * 1.2
    assert DETECTORS[name](ref).update(rng.normal(1.0, size=500)) > threshold


def test_cusum_accumulates_a_small_persistent_shift():
    rng = np.random.default_rng(2)
    ref = rng.normal(size=20_000)
    chart = CUSUM(ref)
    scores = [chart.update(rng.normal(0.1, size=500)) for _ in range(30)]
    assert scores[-1] > 5 * max(scores[0], 1.0)


@pytest.mark.parametrize("bad", [[], [np.nan], [[1.0]]])
def test_bad_input_is_rejected(bad):
    with pytest.raises(ValueError):
        DETECTORS["psi"](np.array(bad))
