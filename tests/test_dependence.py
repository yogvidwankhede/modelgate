"""Intervals for rows that depend on their neighbours."""

import numpy as np
import pytest

from modelgate.cli import main
from modelgate.gates import GatePolicy, evaluate
from modelgate.stats import auto_block, delong, mean_interval, standard_error
from modelgate.synthetic import data
from studies import interval_study
from studies.common import CONFIGS, load_config


def ar(n, rho, seed=0):
    return interval_study.ar1(np.random.default_rng(seed), n, 1, rho)[:, 0]


def test_block_of_zero_is_the_per_row_standard_error():
    d = ar(500, 0.5)
    se, df = standard_error(d)
    assert se == d.std(ddof=1) / np.sqrt(len(d)) and np.isinf(df)


def test_block_variance_matches_the_circular_block_formula():
    d, length = ar(96, 0.7), 8
    wrapped = np.concatenate([d, d])
    means = [wrapped[i : i + length].mean() - d.mean() for i in range(len(d))]
    se, df = standard_error(d, length)
    assert se == pytest.approx(np.sqrt(length * np.mean(np.square(means)) / len(d)))
    assert df == len(d) / length - 1


def test_blocks_widen_the_interval_only_when_rows_are_dependent():
    independent, dependent = ar(20_000, 0.0), ar(20_000, 0.9)
    assert standard_error(independent, 200)[0] / standard_error(independent)[0] == pytest.approx(1, abs=0.2)
    # for AR(1) the true ratio is sqrt((1 + rho) / (1 - rho)), about 4.4
    assert 3.5 < standard_error(dependent, 200)[0] / standard_error(dependent)[0] < 5.0
    assert auto_block(independent) < 10 < auto_block(dependent)
    assert mean_interval(dependent, 0.025, "auto").upper > mean_interval(dependent, 0.025).upper


def test_delong_influence_reproduces_the_auc_variance():
    rng = np.random.default_rng(3)
    y = (rng.random(4000) < 0.4).astype(int)
    score = rng.normal(y, 1.0)
    d = delong(y, score)
    assert d.influence[0].mean() == pytest.approx(0, abs=1e-12)
    assert (d.influence[0] ** 2).sum() / len(y) ** 2 == pytest.approx(d.cov[0, 0], rel=0.01)


def test_gate_with_blocks_runs_every_check(models):
    holdout = data(5, n=4000)
    plain = evaluate(models["full"], models["champion"], holdout, GatePolicy(bootstrap_resamples=100))
    for block in (48, "auto"):
        report = evaluate(models["full"], models["champion"], holdout,
                          GatePolicy(bootstrap_resamples=100, block_rows=block))
        assert [c.name for c in report.checks] == [c.name for c in plain.checks]
        assert [c.estimate for c in report.checks] == pytest.approx([c.estimate for c in plain.checks])
    harmed = evaluate(models["skewed"], models["champion"], holdout,
                      GatePolicy(bootstrap_resamples=100, block_rows=48))
    assert "slice segment=b: fail" in harmed.failures()


def test_cli_accepts_a_block_length(tmp_path, capsys):
    root = ["--root", str(tmp_path / "reg"), "--actor", "t"]
    main(["example", str(tmp_path / "ex")])
    main([*root, "register", str(tmp_path / "ex" / "champion.json")])
    for block in ("48", "auto"):
        assert main([*root, "check", "1", "--eval", str(tmp_path / "ex" / "holdout.npz"),
                     "--block-rows", block]) == 0
    with pytest.raises(SystemExit):
        main([*root, "check", "1", "--eval", "x.npz", "--block-rows", "-1"])


def test_selection_rule_prefers_coverage_then_width():
    config = load_config(CONFIGS / "interval_study.toml")
    names, rhos = list(config["methods"]), config["synthetic"]["rhos"]
    coverage = np.full((len(rhos), len(names)), 0.90)
    coverage[0] = 0.975
    coverage[:, names.index("block_48")] = 0.975
    coverage[:, names.index("block_96")] = 0.975
    width = np.ones_like(coverage)
    width[:, names.index("block_48")] = 0.5
    assert interval_study.choose(config, coverage, width) == "block_48"
    coverage[0] = 0.95
    assert interval_study.choose(config, coverage, width) is None
