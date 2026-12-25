"""How often does each gate pass a candidate whose true degradation is known?

A population of 2,000,000 rows has a known true probability. The champion scores it with some
noise; each candidate gets a different amount of noise, chosen so that its population log loss
differs from the champion's by a target amount. Holdouts are then sampled from that population.
"""

import numpy as np
from scipy.optimize import brentq

from modelgate.stats import delong, ece, ece_delta_interval, log_losses, mean_interval, normal_interval
from studies.common import args, mc_se, save, sigmoid

MARGIN, AUC_MARGIN, ECE_MARGIN, ALPHA = 0.005, 0.005, 0.01, 0.025
OLD_AUC_MARGIN = 0.002  # the point-estimate rule this project used before


def population(n, seed=0):
    rng = np.random.default_rng(seed)
    logit = 1.5 * rng.standard_normal(n)
    y = (rng.random(n) < sigmoid(logit)).astype(int)
    return logit, y, rng.standard_normal(n), rng.standard_normal(n)


def main():
    a = args(__doc__)
    size = 200_000 if a.quick else 2_000_000
    trials = 30 if a.quick else 2000
    ece_trials = 20 if a.quick else 400
    logit, y, e1, e2 = population(size)
    champion = sigmoid(logit + 0.2 * e1)
    base = log_losses(y, champion).mean()

    def excess(noise, target):
        return log_losses(y, sigmoid(logit + noise * e2)).mean() - base - target

    rng = np.random.default_rng(1)
    rows = []
    for target in [-0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01]:
        noise = float(brentq(excess, 0.0, 2.0, args=(target,)))
        cand = sigmoid(logit + noise * e2)
        diff = log_losses(y, cand) - log_losses(y, champion)
        true_auc = delong(y, np.stack([champion, cand])).auc
        for n in [1000, 5000, 20_000]:
            passes = {"old_point_estimate": 0, "interval_log_loss": 0, "interval_auc_and_log_loss": 0}
            for _ in range(trials):
                i = rng.integers(0, size, n)
                d = delong(y[i], np.stack([champion[i], cand[i]]))
                drop = d.auc[0] - d.auc[1]
                se = np.sqrt(max(d.cov[0, 0] + d.cov[1, 1] - 2 * d.cov[0, 1], 0))
                ll_ok = mean_interval(diff[i], ALPHA).upper <= MARGIN
                auc_ok = normal_interval(drop, se, ALPHA).upper <= AUC_MARGIN
                passes["old_point_estimate"] += bool(drop <= OLD_AUC_MARGIN and diff[i].mean() <= MARGIN)
                passes["interval_log_loss"] += bool(ll_ok)
                passes["interval_auc_and_log_loss"] += bool(ll_ok and auc_ok)
            rows.append({
                "true_log_loss_rise": round(float(diff.mean()), 5),
                "true_auc_drop": round(float(true_auc[0] - true_auc[1]), 5),
                "holdout_rows": n,
                "pass_rate": {k: v / trials for k, v in passes.items()},
                "max_mc_se": round(mc_se(0.5, trials), 4),
            })
            print(rows[-1])

    # Calibration check on its own: the candidate ranks exactly like the champion but its logits
    # are stretched, so only calibration differs.
    calibration = []
    base_ece = ece(y, champion)
    for stretch in [1.0, 1.1, 1.2, 1.35]:
        cand = sigmoid(stretch * (logit + 0.2 * e1))
        true_delta = ece(y, cand) - base_ece
        for n in [5000, 20_000]:
            passed = 0
            for t in range(ece_trials):
                i = rng.integers(0, size, n)
                ci = ece_delta_interval(y[i], cand[i], champion[i], ALPHA, 200, seed=t)
                passed += bool(ci.upper <= ECE_MARGIN)
            calibration.append({"logit_stretch": stretch, "true_ece_rise": round(float(true_delta), 5),
                                "holdout_rows": n, "pass_rate": passed / ece_trials,
                                "max_mc_se": round(mc_se(0.5, ece_trials), 4)})
            print(calibration[-1])

    save("gate_study", {
        "population_rows": size, "trials": trials, "ece_trials": ece_trials, "alpha": ALPHA,
        "log_loss_margin": MARGIN, "auc_margin": AUC_MARGIN, "old_auc_margin": OLD_AUC_MARGIN,
        "ece_margin": ECE_MARGIN, "results": rows, "calibration": calibration,
    }, a.quick)


if __name__ == "__main__":
    main()
