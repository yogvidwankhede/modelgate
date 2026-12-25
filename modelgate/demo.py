"""Walk one release cycle on synthetic data: promote, block a bad model, flag drift, roll back."""
import json
import pickle
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from .drift import level, psi
from .registry import GateFailed, Registry


def data(seed, n=20_000, shift=0.0):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 4))
    x[:, 0] += shift
    logit = x @ np.array([1.2, -0.8, 0.5, 0.0])
    return x, (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


def train(registry, columns, seed=1):
    x, y = data(seed)
    tx, ty = data(99)
    model = LogisticRegression().fit(x[:, columns], y)
    p = model.predict_proba(tx[:, columns])[:, 1]
    # pickle is only safe because this process wrote the artifact and the digest is checked on load
    return registry.register(pickle.dumps((columns, model)),
                             {"auc": roc_auc_score(ty, p), "log_loss": log_loss(ty, p)})


def main():
    log = []
    with tempfile.TemporaryDirectory() as root:
        reg = Registry(root)
        weak = train(reg, [1, 2, 3])
        reg.promote(weak)
        log.append({"event": "promoted", "version": weak, **reg.metrics(weak)})
        good = train(reg, [0, 1, 2, 3])
        reg.promote(good)
        log.append({"event": "promoted", "version": good, **reg.metrics(good)})
        broken = train(reg, [2, 3])
        try:
            reg.promote(broken)
        except GateFailed as e:
            log.append({"event": "blocked", "version": broken, "reason": str(e)})
        base = data(1)[0][:, 0]
        for week, shift in enumerate([0.0, 0.1, 0.4, 1.0]):
            value = psi(base, data(200 + week, shift=shift)[0][:, 0])
            log.append({"event": "drift_check", "week": week, "psi": round(value, 4), "level": level(value)})
            if level(value) == "major":
                # Drift says the inputs moved, not that the older model would do better.
                log.append({"event": "retrain_requested", "feature": 0})
        back = reg.rollback("operator: live incident after release")
        log.append({"event": "rolled_back", "to_version": back})
    print(json.dumps(log, indent=1))
    with open("results/release_cycle.json", "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
