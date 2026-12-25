"""What does looking at a canary repeatedly do to its error rate?

Paired per-request log-loss differences are drawn from a synthetic population with a known mean,
and each bound is checked at regular intervals, as a monitoring loop would. The first crossing
ends the stream: abort if the lower bound exceeds the margin, promote if the upper is within it.

To test another sequential method, add a function to BOUNDS and name it in the config.
"""

import numpy as np
from scipy.stats import norm

from modelgate.stats import confidence_sequence, log_losses
from studies.common import main, mc_se, sigmoid
from studies.gate_study import noise_for, population


def fixed_z(looks, mean, sd, monitoring):
    """Fixed-sample bound, wrongly reused at every look."""
    return float(norm.ppf(1 - monitoring["alpha"])) * sd / np.sqrt(looks)


def normal_mixture(looks, mean, sd, monitoring):
    """The bound `modelgate.rollout` uses."""
    unit = [confidence_sequence(int(n), 0.0, 1.0, monitoring["alpha"], monitoring["n_opt"]).upper
            for n in looks]
    return np.array(unit) * sd


# name -> half_width(look sizes, running means, running sds, settings); means and sds are
# (streams, looks) arrays and each entry may use only its own stream up to that look.
BOUNDS = {"fixed_z": fixed_z, "confidence_sequence": normal_mixture}


def first(flags, looks):
    """Label count at each stream's first true flag, or infinity if it never fires."""
    return np.where(flags.any(axis=1), looks[flags.argmax(axis=1)], np.inf)


def run(config, workers):
    pop, m = config["population"], config["monitoring"]
    size, streams, horizon = pop["rows"], m["streams"], m["horizon_labels"]
    looks = np.arange(m["min_labels"], horizon + 1, m["look_every"])
    logit, y, e1, e2 = population(size, pop["seed"])
    champion = sigmoid(logit + pop["champion_noise"] * e1)
    base = log_losses(y, champion).mean()
    rng = np.random.default_rng(m["seed"])
    shape = (len(m["targets"]), len(m["bounds"]), streams)
    raw = {"abort_at": np.empty(shape), "promote_at": np.empty(shape),
           "true_log_loss_rise": np.empty(len(m["targets"]))}
    for a, target in enumerate(m["targets"]):
        noise = noise_for(target, logit, y, e2, base, 3.0)
        diff = log_losses(y, sigmoid(logit + noise * e2)) - log_losses(y, champion)
        raw["true_log_loss_rise"][a] = diff.mean()
        mean, sd = np.empty((streams, len(looks))), np.empty((streams, len(looks)))
        for s in range(streams):
            d = diff[rng.integers(0, size, horizon)]
            c1, c2 = np.cumsum(d)[looks - 1], np.cumsum(d * d)[looks - 1]
            mean[s] = c1 / looks
            sd[s] = np.sqrt((c2 - looks * mean[s] ** 2) / (looks - 1))
        for b, name in enumerate(m["bounds"]):
            half = BOUNDS[name](looks, mean, sd, m)
            aborted = first(mean - half > m["margin"], looks)
            allowed = first(mean + half <= m["margin"], looks)
            raw["abort_at"][a, b] = np.where(aborted < allowed, aborted, np.inf)
            raw["promote_at"][a, b] = np.where(allowed < aborted, allowed, np.inf)
        print(f"sequential: target {target}", flush=True)
    return raw


def summarise(config, raw):
    m = config["monitoring"]
    rows = []
    for a in range(len(m["targets"])):
        row = {"true_log_loss_rise": round(float(raw["true_log_loss_rise"][a]), 5), "margin": m["margin"]}
        for b, name in enumerate(m["bounds"]):
            aborted, promoted = raw["abort_at"][a, b], raw["promote_at"][a, b]
            is_abort, is_promote = np.isfinite(aborted), np.isfinite(promoted)
            row[name] = {
                "abort_rate": float(is_abort.mean()),
                "promote_rate": float(is_promote.mean()),
                "undecided_rate": float((~is_abort & ~is_promote).mean()),
                "median_labels_to_abort": float(np.median(aborted[is_abort])) if is_abort.any() else None,
                "median_labels_to_promote":
                    float(np.median(promoted[is_promote])) if is_promote.any() else None,
            }
        rows.append(row)
    return {"max_mc_se": round(mc_se(0.5, raw["abort_at"].shape[2]), 4), "results": rows}


if __name__ == "__main__":
    main("sequential_study.toml", run, summarise, __doc__)
