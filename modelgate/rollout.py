"""Staged rollout: shadow, then canary, then promotion.

Both models score every request, so online evidence is paired. The guard watches the difference
in log loss between challenger and champion with a confidence sequence, which stays valid however
often it is looked at. It aborts when the challenger is shown to be worse than the margin and
allows promotion only when it is shown not to be.

This assumes the label does not depend on which model served the request. That holds for
forecasting-style predictions and fails where the prediction changes the outcome.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from .gates import GatePolicy
from .models import EvalSet, LinearModel
from .registry import Conflict, GateFailed, Registry, RegistryError
from .stats import Interval, confidence_sequence, log_losses


@dataclass(frozen=True)
class RolloutPolicy:
    alpha: float = 0.025
    margin: float = 0.01  # tolerated rise in mean log loss
    min_labels: int = 500  # no decision before this, so the variance estimate has settled
    max_errors: int = 5  # challenger scoring failures before it is pulled


def assigned(rollout_id: int, unit: str, fraction: float) -> bool:
    """Deterministic canary split: a unit stays on the same side, and raising the fraction only
    moves units from champion to challenger."""
    h = hashlib.sha256(f"{rollout_id}:{unit}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < fraction


class Router:
    def __init__(self, registry: Registry, policy: RolloutPolicy | None = None):
        self.registry = registry
        self.policy = policy or RolloutPolicy()
        self._models: dict[int, LinearModel] = {}  # versions are immutable, so never stale

    def _model(self, version: int) -> LinearModel:
        if version not in self._models:
            self._models[version] = self.registry.load(version)
        return self._models[version]

    def active(self) -> dict[str, Any] | None:
        with self.registry.connect() as db:
            row = db.execute("select * from rollouts where status = 'active'").fetchone()
        return dict(row) if row else None

    def interval(self, rollout: dict[str, Any]) -> Interval:
        n = rollout["n"]
        var = rollout["m2"] / (n - 1) if n > 1 else 0.0
        return confidence_sequence(n, rollout["mean"], var, self.policy.alpha)

    def start(
        self, challenger: int, data: EvalSet, gates: GatePolicy | None = None, actor: str = "unknown"
    ) -> int:
        """Begin shadowing. The offline gates must pass first."""
        gates = gates or GatePolicy()
        champion, report = self.registry.check(challenger, data, gates)
        if champion is None:
            raise RegistryError("nothing in production; promote a first model directly")
        payload = self.registry.gate_payload(challenger, champion, data, gates, report)
        with self.registry.transaction() as db:
            self.registry.require_champion(db, champion)
            if not report.passed:
                self.registry.record(db, actor, "rollout_refused", payload)
            elif db.execute("select 1 from rollouts where status = 'active'").fetchone():
                raise Conflict("a rollout is already active")
            else:
                cur = db.execute(
                    "insert into rollouts(champion, challenger, fraction, status) values (?, ?, 0, 'active')",
                    (champion, challenger),
                )
                rollout_id = int(cur.lastrowid or 0)
                self.registry.record(db, actor, "rollout_started", {**payload, "rollout": rollout_id})
        if not report.passed:
            raise GateFailed("; ".join(report.failures()), report)
        return rollout_id

    def set_fraction(self, fraction: float, actor: str = "unknown") -> None:
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be between 0 and 1")
        with self.registry.transaction() as db:
            row = db.execute("select * from rollouts where status = 'active'").fetchone()
            if row is None:
                raise RegistryError("no active rollout")
            db.execute("update rollouts set fraction = ? where id = ?", (fraction, row["id"]))
            self.registry.record(db, actor, "rollout_fraction", {"rollout": row["id"], "fraction": fraction})

    def abort(self, reason: str, actor: str = "unknown") -> None:
        with self.registry.transaction() as db:
            row = db.execute("select id from rollouts where status = 'active'").fetchone()
            if row is None:
                raise RegistryError("no active rollout")
            db.execute("update rollouts set status = 'aborted', reason = ? where id = ?", (reason, row["id"]))
            self.registry.record(db, actor, "rollout_aborted", {"rollout": row["id"], "reason": reason})

    def predict(self, request_id: str, features: dict[str, float], unit: str | None = None) -> dict[str, Any]:
        rollout = self.active()
        champion = rollout["champion"] if rollout else self.registry.production()
        if champion is None:
            raise RegistryError("nothing in production")
        p_champion = self._score(champion, features)
        p_challenger, failed = None, False
        if rollout:
            try:
                p_challenger = self._score(rollout["challenger"], features)
            except Exception:  # a broken challenger must not break serving
                failed = True
        use_challenger = (
            rollout is not None
            and p_challenger is not None
            and assigned(rollout["id"], unit or request_id, rollout["fraction"])
        )
        served = rollout["challenger"] if rollout and use_challenger else champion
        p_served = p_challenger if use_challenger else p_champion
        with self.registry.transaction() as db:
            prior = db.execute(
                "select served, p_served from predictions where request_id = ?", (request_id,)
            ).fetchone()
            if prior:  # a retried request gets the answer it got the first time
                served, p_served = prior["served"], prior["p_served"]
                return {"request_id": request_id, "version": served, "probability": p_served}
            db.execute(
                "insert into predictions values (?, ?, ?, ?, ?, ?, ?, null)",
                (request_id, rollout["id"] if rollout else None, champion, served, p_champion,
                 p_challenger, p_served),
            )
            if failed and rollout:
                self._count_error(db, rollout["id"])
        return {"request_id": request_id, "version": served, "probability": p_served}

    def _score(self, version: int, features: dict[str, float]) -> float:
        model = self._model(version)
        missing = [f for f in model.features if f not in features]
        if missing:
            raise ValueError(f"missing features {missing}")
        return float(model.predict(np.array([[features[f] for f in model.features]]))[0])

    def _count_error(self, db: Any, rollout_id: int) -> None:
        db.execute("update rollouts set errors = errors + 1 where id = ?", (rollout_id,))
        row = db.execute("select * from rollouts where id = ?", (rollout_id,)).fetchone()
        if row["status"] == "active" and row["errors"] >= self.policy.max_errors:
            db.execute("update rollouts set status = 'aborted', reason = 'challenger errors' where id = ?",
                       (rollout_id,))
            self.registry.record(db, "guard", "rollout_aborted",
                                 {"rollout": rollout_id, "reason": "challenger errors"})

    def feedback(self, request_id: str, label: int) -> None:
        """Record an outcome, update the paired statistics and let the guard act."""
        if label not in (0, 1):
            raise ValueError("label must be 0 or 1")
        with self.registry.transaction() as db:
            p = db.execute("select * from predictions where request_id = ?", (request_id,)).fetchone()
            if p is None:
                raise KeyError(f"unknown request {request_id}")
            if p["label"] is not None:
                if p["label"] != label:
                    raise Conflict("a different label was already recorded")
                return
            db.execute("update predictions set label = ? where request_id = ?", (label, request_id))
            if p["p_challenger"] is None:
                return
            r = db.execute("select * from rollouts where id = ?", (p["rollout_id"],)).fetchone()
            if r["status"] != "active":
                return
            losses = log_losses(np.array(label), np.array([p["p_champion"], p["p_challenger"]]))
            d = float(losses[1] - losses[0])
            n = r["n"] + 1  # Welford's update
            mean = r["mean"] + (d - r["mean"]) / n
            m2 = r["m2"] + (d - r["mean"]) * (d - mean)
            db.execute("update rollouts set n = ?, mean = ?, m2 = ? where id = ?", (n, mean, m2, r["id"]))
            ci = self.interval({"n": n, "mean": mean, "m2": m2})
            if n >= self.policy.min_labels and ci.lower > self.policy.margin:
                db.execute("update rollouts set status = 'aborted', reason = 'log loss' where id = ?",
                           (r["id"],))
                self.registry.record(db, "guard", "rollout_aborted", {
                    "rollout": r["id"], "reason": "log loss", "labels": n,
                    "difference": mean, "lower": ci.lower,
                })

    def status(self) -> dict[str, Any]:
        with self.registry.connect() as db:
            row = db.execute("select * from rollouts order by id desc limit 1").fetchone()
        out: dict[str, Any] = {"production": self.registry.production(), "rollout": None}
        if row:
            r = dict(row)
            ci = self.interval(r)
            out["rollout"] = {
                **{k: r[k] for k in ("id", "champion", "challenger", "fraction", "status", "reason")},
                "errors": r["errors"],
                "labels": r["n"],
                "log_loss_difference": r["mean"],
                "lower": None if np.isinf(ci.lower) else ci.lower,
                "upper": None if np.isinf(ci.upper) else ci.upper,
                "margin": self.policy.margin,
                "promotable": r["status"] == "active" and self._promotable(r),
            }
        return out

    def _promotable(self, r: dict[str, Any]) -> bool:
        return r["n"] >= self.policy.min_labels and self.interval(r).upper <= self.policy.margin

    def promote(self, actor: str = "unknown") -> int:
        """Make the challenger champion. Needs online evidence; there is no force flag."""
        with self.registry.transaction() as db:
            row = db.execute("select * from rollouts where status = 'active'").fetchone()
            if row is None:
                raise RegistryError("no active rollout")
            r = dict(row)
            self.registry.require_champion(db, r["champion"])
            if not self._promotable(r):
                raise GateFailed(f"not enough online evidence after {r['n']} labels")
            self.registry.load(r["challenger"])
            db.execute("insert into history(version, action) values (?, 'promote')", (r["challenger"],))
            db.execute("update rollouts set status = 'promoted' where id = ?", (r["id"],))
            self.registry.record(db, actor, "rollout_promoted", {
                "rollout": r["id"], "version": r["challenger"], "labels": r["n"], "difference": r["mean"],
                "upper": self.interval(r).upper,
            })
        return int(r["challenger"])
