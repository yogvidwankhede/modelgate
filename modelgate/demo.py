"""One release cycle on synthetic data: gates, shadow, canary, promotion, rollback, drift.

Writes results/release_cycle.json. Everything is seeded, so reruns give the same numbers up to
floating-point differences between platforms.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from .drift import PSI, calibrate
from .gates import GateReport
from .registry import GateFailed, Registry
from .rollout import Router
from .synthetic import data, train


def _summary(report: GateReport) -> dict[str, Any]:
    return {
        "metrics": {k: round(v, 4) for k, v in report.metrics.items()},
        "checks": [
            {"name": c.name, "status": c.status, "estimate": round(c.estimate, 4),
             "upper": round(c.upper, 4), "margin": c.margin}
            for c in report.checks
        ],
    }


def _traffic(router: Router, seed: int, prefix: str, skew_x2: bool) -> dict[str, Any]:
    """Send labelled requests until the guard aborts or the evidence allows promotion."""
    live = data(seed, n=12_000)
    sign = np.where(np.array(live.features) == "x2", -1.0, 1.0) if skew_x2 else 1.0
    for i, (row, label) in enumerate(zip(live.x * sign, live.y, strict=True)):
        router.predict(f"{prefix}{i}", dict(zip(live.features, row.tolist(), strict=True)))
        router.feedback(f"{prefix}{i}", int(label))
        state = router.status()["rollout"]
        if state["status"] != "active" or (state["promotable"] and state["fraction"] > 0):
            break
        if i == 199 and not skew_x2:  # the first attempt stays in shadow
            router.set_fraction(0.1, "demo")
    return {
        "event": "online_evidence", "status": state["status"], "labels": state["labels"],
        "log_loss_difference": round(state["log_loss_difference"], 5),
        "lower": round(state["lower"], 5), "upper": round(state["upper"], 5), "margin": state["margin"],
    }


def run(root: str) -> list[dict[str, Any]]:
    log: list[dict[str, Any]] = []
    registry = Registry(root)
    router = Router(registry)
    train_set, holdout = data(1), data(99)

    def promoted(version: int) -> None:
        report = registry.promote(version, holdout, actor="demo")
        log.append({"event": "promoted", "version": version, **_summary(report)})

    promoted(registry.register(train(train_set, ("x1", "x2", "x3")), "demo"))
    champion = registry.register(train(train_set, ("x0", "x1", "x3")), "demo")
    promoted(champion)

    # Better than the champion overall (it uses x2), but wrong about x0 inside segment b.
    full = train(train_set)
    coef = full.coef.copy()
    coef[full.features.index("x0_if_b")] = -0.45
    skewed = registry.register(replace(full, coef=coef), "demo")
    try:
        registry.promote(skewed, holdout, actor="demo")
    except GateFailed as e:
        assert e.report is not None
        log.append({"event": "blocked", "version": skewed, **_summary(e.report)})

    # Passes offline, but the live pipeline sends x2 with the wrong sign.
    challenger = registry.register(full, "demo")
    router.start(challenger, holdout, actor="demo")
    log.append(_traffic(router, 500, "skewed-", skew_x2=True))
    router.start(challenger, holdout, actor="demo")  # pipeline fixed, try again
    log.append(_traffic(router, 501, "fixed-", skew_x2=False))
    log.append({"event": "rollout_promoted", "version": router.promote("demo")})

    reference = data(1).x[:, 0]
    threshold = calibrate("psi", reference, window_size=2000)
    detector = PSI(reference)
    for week, shift in enumerate([0.0, 0.05, 0.2, 0.5]):
        score = detector.update(data(200 + week, n=2000, shift=shift).x[:, 0])
        log.append({"event": "drift_check", "week": week, "true_shift": shift, "psi": round(score, 4),
                    "threshold": round(threshold, 4), "alarm": score > threshold})

    back = registry.rollback("demo: operator rollback", "demo", expected=challenger)
    log.append({"event": "rolled_back", "to_version": back})
    registry.verify_audit()
    log.append({"event": "audit_verified", "entries": len(registry.audit_log())})
    return log


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results/release_cycle.json"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        log = run(root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(log, indent=1) + "\n")
    print(args.out.read_text())


if __name__ == "__main__":
    main()
