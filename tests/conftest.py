from dataclasses import replace

import pytest

from modelgate.gates import GatePolicy
from modelgate.registry import Registry
from modelgate.synthetic import data, train

FAST = GatePolicy(bootstrap_resamples=200)


@pytest.fixture(scope="session")
def sets():
    return data(1, n=8000), data(99, n=8000)


@pytest.fixture(scope="session")
def models(sets):
    """weak < champion < full; skewed beats champion overall but harms segment b."""
    train_set, _ = sets
    full = train(train_set)
    coef = full.coef.copy()
    coef[full.features.index("x0_if_b")] = -0.45
    return {
        "weak": train(train_set, ("x1", "x2", "x3")),
        "champion": train(train_set, ("x0", "x1", "x3")),
        "full": full,
        "skewed": replace(full, coef=coef),
    }


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "reg")
