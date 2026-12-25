"""How often does each gate pass a candidate whose true degradation is known?

A synthetic population has a known true probability. The champion scores it with some noise; each
candidate gets a different amount of noise, chosen so that its population log loss differs from
the champion's by a target amount. Holdouts are then sampled from that population.

To compare another decision rule, add a function to RULES. It sees the per-holdout statistics, so
`--resummarise` evaluates it on the saved run without sampling again.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from modelgate.stats import delong, ece, ece_delta_interval, log_losses
from studies.common import main, mc_se, sigmoid

# name -> rule(statistics, gate settings) -> boolean array, True where the candidate passes
RULES = {
    "old_point_estimate": lambda s, g: (
        (s["auc_drop"] <= g["old_auc_margin"]) & (s["log_loss_rise"] <= g["log_loss_margin"])),
    "interval_log_loss": lambda s, g: upper(s, "log_loss_rise", "log_loss_se", g) <= g["log_loss_margin"],
    "interval_auc_and_log_loss": lambda s, g: (
        (upper(s, "log_loss_rise", "log_loss_se", g) <= g["log_loss_margin"])
        & (upper(s, "auc_drop", "auc_se", g) <= g["auc_margin"])),
}
STATISTICS = ("auc_drop", "auc_se", "log_loss_rise", "log_loss_se")


def upper(statistics, estimate, se, gate):
    return statistics[estimate] + float(norm.ppf(1 - gate["alpha"])) * statistics[se]


def population(n, seed=0):
    rng = np.random.default_rng(seed)
    logit = 1.5 * rng.standard_normal(n)
    y = (rng.random(n) < sigmoid(logit)).astype(int)
    return logit, y, rng.standard_normal(n), rng.standard_normal(n)


def noise_for(target, logit, y, e2, base, high):
    """Noise level at which a candidate's population log loss is `base + target`."""
    return float(brentq(lambda s: log_losses(y, sigmoid(logit + s * e2)).mean() - base - target, 0.0, high))


def run(config, workers):
    pop, sampling, cal = config["population"], config["sampling"], config["calibration"]
    size, trials = pop["rows"], sampling["trials"]
    targets, holdouts = sampling["targets"], sampling["holdout_rows"]
    logit, y, e1, e2 = population(size, pop["seed"])
    champion = sigmoid(logit + pop["champion_noise"] * e1)
    base = log_losses(y, champion).mean()
    rng = np.random.default_rng(sampling["seed"])
    raw = {k: np.empty((len(targets), len(holdouts), trials)) for k in STATISTICS}
    raw["true_log_loss_rise"], raw["true_auc_drop"] = np.empty(len(targets)), np.empty(len(targets))
    for a, target in enumerate(targets):
        cand = sigmoid(logit + noise_for(target, logit, y, e2, base, 2.0) * e2)
        diff = log_losses(y, cand) - log_losses(y, champion)
        true_auc = delong(y, np.stack([champion, cand])).auc
        raw["true_log_loss_rise"][a], raw["true_auc_drop"][a] = diff.mean(), true_auc[0] - true_auc[1]
        for b, n in enumerate(holdouts):
            for t in range(trials):
                i = rng.integers(0, size, n)
                d = delong(y[i], np.stack([champion[i], cand[i]]))
                sample = diff[i]
                raw["auc_drop"][a, b, t] = d.auc[0] - d.auc[1]
                raw["auc_se"][a, b, t] = np.sqrt(max(d.cov[0, 0] + d.cov[1, 1] - 2 * d.cov[0, 1], 0))
                raw["log_loss_rise"][a, b, t] = sample.mean()
                raw["log_loss_se"][a, b, t] = sample.std(ddof=1) / np.sqrt(n)
            print(f"gates: target {target} rows {n}", flush=True)

    # Calibration check on its own: the candidate ranks exactly like the champion but its logits
    # are stretched, so only calibration differs.
    shape = (len(cal["stretches"]), len(cal["holdout_rows"]), cal["trials"])
    raw["ece_upper"], raw["true_ece_rise"] = np.empty(shape), np.empty(len(cal["stretches"]))
    base_ece = ece(y, champion)
    for a, stretch in enumerate(cal["stretches"]):
        cand = sigmoid(stretch * (logit + pop["champion_noise"] * e1))
        raw["true_ece_rise"][a] = ece(y, cand) - base_ece
        for b, n in enumerate(cal["holdout_rows"]):
            for t in range(cal["trials"]):
                i = rng.integers(0, size, n)
                ci = ece_delta_interval(y[i], cand[i], champion[i], config["gate"]["alpha"],
                                        cal["resamples"], seed=t)
                raw["ece_upper"][a, b, t] = ci.upper
            print(f"gates: stretch {stretch} rows {n}", flush=True)
    return raw


def summarise(config, raw):
    sampling, gate, cal = config["sampling"], config["gate"], config["calibration"]
    rows = []
    for a in range(len(sampling["targets"])):
        for b, n in enumerate(sampling["holdout_rows"]):
            cell = {k: raw[k][a, b] for k in STATISTICS}
            trials = len(cell["auc_drop"])
            rows.append({
                "true_log_loss_rise": round(float(raw["true_log_loss_rise"][a]), 5),
                "true_auc_drop": round(float(raw["true_auc_drop"][a]), 5),
                "holdout_rows": n,
                "pass_rate": {name: float(rule(cell, gate).mean()) for name, rule in RULES.items()},
                "max_mc_se": round(mc_se(0.5, trials), 4),
            })
    calibration = []
    for a, stretch in enumerate(cal["stretches"]):
        for b, n in enumerate(cal["holdout_rows"]):
            uppers = raw["ece_upper"][a, b]
            calibration.append({
                "logit_stretch": stretch, "true_ece_rise": round(float(raw["true_ece_rise"][a]), 5),
                "holdout_rows": n, "pass_rate": float((uppers <= gate["ece_margin"]).mean()),
                "max_mc_se": round(mc_se(0.5, len(uppers)), 4),
            })
    return {"results": rows, "calibration": calibration}


if __name__ == "__main__":
    main("gate_study.toml", run, summarise, __doc__)
