import json
from dataclasses import replace

import numpy as np
import pytest

from modelgate.gates import FAIL, INCONCLUSIVE, PASS, SKIPPED, GatePolicy, evaluate
from modelgate.models import EvalSet, LinearModel
from modelgate.synthetic import data

from .conftest import FAST


def test_model_and_evalset_round_trip(models, sets):
    model, holdout = models["full"], sets[1]
    again = LinearModel.from_bytes(model.to_bytes())
    np.testing.assert_array_equal(again.predict(holdout.x), model.predict(holdout.x))
    loaded = EvalSet.from_bytes(holdout.to_bytes())
    np.testing.assert_array_equal(loaded.x, holdout.x)
    assert loaded.slices.keys() == holdout.slices.keys()


@pytest.mark.parametrize("change", [{"scale": [0.0]}, {"coef": [float("nan")]}, {"mean": [1.0, 2.0]},
                                    {"format": "pickle"}])
def test_malformed_artifacts_are_rejected(change):
    doc = json.loads(LinearModel(("a",), [0.0], [1.0], [1.0], 0.0).to_bytes())
    doc.update(change)
    with pytest.raises(ValueError):
        LinearModel.from_bytes(json.dumps(doc).encode())


def test_better_model_passes(models, sets):
    report = evaluate(models["full"], models["champion"], sets[1], FAST)
    assert report.passed, report.failures()


def test_worse_model_fails(models, sets):
    report = evaluate(models["weak"], models["champion"], sets[1], FAST)
    assert not report.passed
    assert {c.name: c.status for c in report.checks}["auc"] == FAIL


def test_slice_harm_blocks_although_every_aggregate_check_passes(models, sets):
    report = evaluate(models["skewed"], models["champion"], sets[1], FAST)
    status = {c.name: c.status for c in report.checks}
    assert status["auc"] == status["log loss"] == PASS
    assert status["slice segment=b"] == FAIL
    assert not report.passed


def test_small_slices_are_reported_not_tested(models, sets):
    report = evaluate(models["full"], models["champion"], sets[1],
                      replace(FAST, min_slice_rows=100_000))
    assert [c.status for c in report.checks if c.name.startswith("slice")] == [SKIPPED, SKIPPED]


def test_too_little_data_to_tell_is_inconclusive_and_blocks(models):
    champion = models["full"]
    noisy = replace(champion, coef=champion.coef + np.array([0.0, 0.0, -0.25, 0.0, 0.0]))
    report = evaluate(noisy, champion, data(5, n=1500), GatePolicy(bootstrap_resamples=0))
    assert INCONCLUSIVE in [c.status for c in report.checks]
    assert not report.passed


def test_holdout_below_minimum_blocks(models):
    report = evaluate(models["full"], models["champion"], data(5, n=200), FAST)
    assert not report.passed
    assert report.checks[0].name == "holdout size"


def test_first_model_must_clear_the_auc_floor(models, sets):
    assert evaluate(models["weak"], None, sets[1], FAST).passed
    useless = LinearModel(("x3",), [0.0], [1.0], [1.0], 0.0)
    assert not evaluate(useless, None, sets[1], FAST).passed


def test_missing_feature_is_an_error(models):
    narrow = EvalSet(("x0",), np.zeros((4, 1)), np.array([0, 1, 0, 1]))
    with pytest.raises(ValueError, match="lacks features"):
        evaluate(models["full"], None, narrow)
