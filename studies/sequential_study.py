"""What does looking at a canary repeatedly do to its error rate?

Paired per-request log-loss differences are drawn from a population with a known mean, and the
guard is evaluated every 100 labels from 500 up to 20,000, as a monitoring loop would. Compares
a fixed-sample z bound with the confidence sequence the router uses.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from modelgate.rollout import RolloutPolicy
from modelgate.stats import confidence_sequence, log_losses
from studies.common import args, mc_se, save, sigmoid
from studies.gate_study import population


def first(flags, looks):
    """Label count at each stream's first true flag, or -1 if it never fires."""
    return np.where(flags.any(axis=1), looks[flags.argmax(axis=1)], -1)


def main():
    a = args(__doc__)
    size = 200_000 if a.quick else 2_000_000
    streams = 50 if a.quick else 4000
    horizon, policy = 20_000, RolloutPolicy()
    looks = np.arange(policy.min_labels, horizon + 1, 100)
    logit, y, e1, e2 = population(size)
    champion = sigmoid(logit + 0.2 * e1)
    base = log_losses(y, champion).mean()
    z = float(norm.ppf(1 - policy.alpha))
    # radius of the confidence sequence at each look, for unit variance
    radius = np.array([confidence_sequence(int(n), 0.0, 1.0, policy.alpha).upper for n in looks])
    rng = np.random.default_rng(2)
    rows = []
    for target in [0.0, policy.margin, 2 * policy.margin, 4 * policy.margin]:
        noise = float(brentq(
            lambda s, t=target: log_losses(y, sigmoid(logit + s * e2)).mean() - base - t, 0.0, 3.0))
        diff = log_losses(y, sigmoid(logit + noise * e2)) - log_losses(y, champion)
        mean, sd = np.empty((streams, len(looks))), np.empty((streams, len(looks)))
        for s in range(streams):
            d = diff[rng.integers(0, size, horizon)]
            c1, c2 = np.cumsum(d)[looks - 1], np.cumsum(d * d)[looks - 1]
            mean[s] = c1 / looks
            sd[s] = np.sqrt((c2 - looks * mean[s] ** 2) / (looks - 1))
        row = {"true_log_loss_rise": round(float(diff.mean()), 5), "margin": policy.margin}
        for name, half in [("fixed_z", z * sd / np.sqrt(looks)), ("confidence_sequence", radius * sd)]:
            aborted = first(mean - half > policy.margin, looks)
            allowed = first(mean + half <= policy.margin, looks)
            # whichever happens first ends the rollout
            a_t = np.where(aborted < 0, np.inf, aborted)
            p_t = np.where(allowed < 0, np.inf, allowed)
            is_abort, is_promote = a_t < p_t, p_t < a_t
            row[name] = {
                "abort_rate": float(is_abort.mean()),
                "promote_rate": float(is_promote.mean()),
                "undecided_rate": float((~is_abort & ~is_promote).mean()),
                "median_labels_to_abort": float(np.median(a_t[is_abort])) if is_abort.any() else None,
                "median_labels_to_promote": float(np.median(p_t[is_promote])) if is_promote.any() else None,
            }
        rows.append(row)
        print(row)
    save("sequential_study", {
        "streams": streams, "horizon_labels": horizon, "look_every": 100, "alpha": policy.alpha,
        "min_labels": policy.min_labels, "max_mc_se": round(mc_se(0.5, streams), 4), "results": rows,
    }, a.quick)


if __name__ == "__main__":
    main()
