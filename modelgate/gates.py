"""Promotion gates: paired non-inferiority tests of a candidate against the champion.

A candidate is promoted only if the data shows it is not worse than the champion by more than a
margin. "No significant difference" is not enough, so a holdout too small to tell blocks too.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from .models import EvalSet, LinearModel
from .stats import (
    Interval,
    block_length,
    delong,
    ece,
    ece_delta_interval,
    log_losses,
    mean_interval,
    normal_interval,
    standard_error,
)

PASS, FAIL, INCONCLUSIVE, SKIPPED = "pass", "fail", "inconclusive", "skipped"


@dataclass(frozen=True)
class GatePolicy:
    alpha: float = 0.025  # one-sided level of every bound
    auc_margin: float = 0.005
    log_loss_margin: float = 0.005
    ece_margin: float = 0.01
    slice_log_loss_margin: float = 0.02
    min_slice_rows: int = 200
    min_rows: int = 1000
    min_first_auc: float = 0.55  # floor for the first model, which has no champion to compare with
    bootstrap_resamples: int = 1000
    # 0 treats holdout rows as independent. A row count or "auto" requires rows in time order and
    # widens the paired checks for dependence between neighbouring rows (circular block bootstrap).
    block_rows: int | str = 0


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    estimate: float  # paired checks: candidate minus champion, signed so positive is worse
    lower: float
    upper: float
    margin: float
    rows: int


@dataclass(frozen=True)
class GateReport:
    passed: bool
    checks: list[Check] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def failures(self) -> list[str]:
        return [f"{c.name}: {c.status}" for c in self.checks if c.status in (FAIL, INCONCLUSIVE)]


def _non_inferiority(name: str, ci: Interval, margin: float, rows: int) -> Check:
    status = PASS if ci.upper <= margin else FAIL if ci.lower > margin else INCONCLUSIVE
    return Check(name, status, ci.estimate, ci.lower, ci.upper, margin, rows)


def _slice_checks(data: EvalSet, diff: np.ndarray, policy: GatePolicy) -> list[Check]:
    """Block a slice only on evidence of harm, with Holm's correction across slices.

    Demanding proof of non-inferiority in every small slice would block nearly everything. So a
    passing slice means "no harm detected", not "shown safe"; the upper bound says how much
    harm the data could still hide.
    """
    groups: list[tuple[str, np.ndarray]] = []
    checks: list[Check] = []
    for column, labels in sorted(data.slices.items()):
        for value in np.unique(labels):
            mask = labels == value
            name = f"slice {column}={value}"
            if mask.sum() < policy.min_slice_rows:
                checks.append(Check(name, SKIPPED, float(diff[mask].mean()), -np.inf, np.inf,
                                    policy.slice_log_loss_margin, int(mask.sum())))
            else:
                groups.append((name, mask))
    if not groups:
        return checks
    margin = policy.slice_log_loss_margin
    tests = []  # (p-value, -statistic, name, estimate, standard error, degrees of freedom, rows)
    for name, mask in groups:
        d = diff[mask]
        estimate = float(d.mean())
        if policy.block_rows == 0:
            se, df = standard_error(d)
        else:  # rows of a slice are not consecutive, so use their pull on the mean over all rows
            pull = np.where(mask, diff - estimate, 0.0) / mask.mean()
            se, df = standard_error(pull, policy.block_rows)
        excess = estimate - margin
        z = float(excess / se) if se > 0 else float(np.sign(excess) * np.inf)
        p = float(student_t.sf(z, df) if np.isfinite(df) else norm.sf(z))
        tests.append((p, -z, name, estimate, se, df, len(d)))

    still_rejecting = True
    for rank, (_, _, name, estimate, se, df, rows) in enumerate(sorted(tests)):
        ci = normal_interval(estimate, se, policy.alpha / (len(tests) - rank), df)
        still_rejecting = still_rejecting and ci.lower > margin
        checks.append(Check(name, FAIL if still_rejecting else PASS, ci.estimate, ci.lower, ci.upper,
                            margin, rows))
    return checks


def evaluate(
    candidate: LinearModel, champion: LinearModel | None, data: EvalSet, policy: GatePolicy | None = None
) -> GateReport:
    policy = policy or GatePolicy()
    y = data.y
    p_new = candidate.predict(data.columns(candidate.features))
    enough = len(y) >= policy.min_rows and min(int(y.sum()), int(len(y) - y.sum())) >= 20
    if not enough:
        check = Check("holdout size", FAIL, 0.0, 0.0, 0.0, float(policy.min_rows), len(y))
        return GateReport(False, [check], {"rows": float(len(y))})
    metrics = {
        "rows": float(len(y)),
        "auc": float(delong(y, p_new).auc[0]),
        "log_loss": float(log_losses(y, p_new).mean()),
        "ece": ece(y, p_new),
    }
    if champion is None:
        d = delong(y, p_new)
        ci = normal_interval(float(d.auc[0]), float(np.sqrt(d.cov[0, 0])), policy.alpha)
        status = PASS if ci.lower >= policy.min_first_auc else FAIL
        check = Check("auc floor", status, ci.estimate, ci.lower, ci.upper, policy.min_first_auc, len(y))
        return GateReport(status == PASS, [check], metrics)

    p_old = champion.predict(data.columns(champion.features))
    both = delong(y, np.stack([p_old, p_new]))
    drop = float(both.auc[0] - both.auc[1])
    var = float(both.cov[0, 0] + both.cov[1, 1] - 2 * both.cov[0, 1])
    diff = log_losses(y, p_new) - log_losses(y, p_old)
    if policy.block_rows == 0:
        auc_interval = normal_interval(drop, np.sqrt(max(var, 0.0)), policy.alpha)
    else:
        se, df = standard_error(both.influence[0] - both.influence[1], policy.block_rows)
        auc_interval = normal_interval(drop, se, policy.alpha, df)
    checks = [
        _non_inferiority("auc", auc_interval, policy.auc_margin, len(y)),
        _non_inferiority("log loss", mean_interval(diff, policy.alpha, policy.block_rows),
                         policy.log_loss_margin, len(y)),
    ]
    if policy.bootstrap_resamples:
        block = 0 if policy.block_rows == 0 else block_length(diff, policy.block_rows)
        ci = ece_delta_interval(y, p_new, p_old, policy.alpha, policy.bootstrap_resamples, block=block)
        checks.append(_non_inferiority("calibration (ECE)", ci, policy.ece_margin, len(y)))
    checks += _slice_checks(data, diff, policy)
    passed = all(c.status in (PASS, SKIPPED) for c in checks)
    return GateReport(passed, checks, metrics)
