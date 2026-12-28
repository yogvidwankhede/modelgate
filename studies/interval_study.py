"""Do the gate's bounds survive rows that depend on their neighbours? Plan: docs/INTERVALS_PLAN.md.

Synthetic part: a stationary stream whose rows have the same distribution as independent draws but
are correlated in time, so the true difference between two models is known and coverage of each
bound can be counted. It is used to choose a method.

Real part: the Electricity replays of studies/real_data_study.py, scored with every method. There is
no true value there, only the next window.

    python -m studies.electricity       once, to fetch the data
    python -m studies.interval_study
"""

import tomllib

import numpy as np
from scipy.signal import lfilter

from modelgate.stats import log_losses, quantile, standard_error
from modelgate.synthetic import WEIGHTS, data, train
from studies import electricity
from studies.common import CONFIGS, main, mc_se, sigmoid
from studies.real_data_study import design, fit, retrain_times

LATENT = 1.0  # weight of the latent term in the label's logit
FEATURES = 3  # x0 to x2 carry signal; x3 and x0_if_b have no true effect


def ar1(rng, rows, columns, rho):
    """Stationary AR(1) columns with standard normal marginals."""
    noise = rng.standard_normal((rows, columns))
    noise[1:] *= np.sqrt(1 - rho**2)
    return lfilter([1.0], [1.0, -rho], noise, axis=0)


def stream(rng, rows, rho, champion, candidate):
    """Per-row log-loss difference, candidate minus champion, on rows in time order."""
    z = ar1(rng, rows, FEATURES + 1, rho)
    x = np.zeros((rows, len(WEIGHTS)))
    x[:, :FEATURES] = z[:, :FEATURES]
    y = (rng.random(rows) < sigmoid(x @ WEIGHTS + LATENT * z[:, FEATURES])).astype(int)
    old = champion.predict(x[:, [0, 1, 3]])
    new = candidate.predict(x)
    return log_losses(y, new) - log_losses(y, old)


def bounds(diff, methods, alpha):
    """Mean difference and each method's one-sided half-width."""
    half = []
    for block in methods.values():
        se, df = standard_error(diff, block)
        half.append(quantile(alpha, df) * se)
    return diff.mean(), np.array(half)


def synthetic_part(config):
    s, methods, alpha = config["synthetic"], config["methods"], config["gate"]["alpha"]
    train_set = data(1)
    champion, candidate = train(train_set, ("x0", "x1", "x3")), train(train_set)
    rng = np.random.default_rng([s["seed"], 0])
    # rows are independent at rho = 0 and have the same distribution at every rho
    truth = float(stream(rng, s["population_rows"], 0.0, champion, candidate).mean())
    mean = np.empty((len(s["rhos"]), s["trials"]))
    half = np.empty((len(s["rhos"]), s["trials"], len(methods)))
    for a, rho in enumerate(s["rhos"]):
        rng = np.random.default_rng([s["seed"], 1, a])
        for t in range(s["trials"]):
            diff = stream(rng, s["rows"], rho, champion, candidate)
            mean[a, t], half[a, t] = bounds(diff, methods, alpha)
        print(f"intervals: rho {rho} done", flush=True)
    return {"synthetic_truth": np.array(truth), "synthetic_mean": mean, "synthetic_half": half}


def real_part(config):
    """Holdout bound and next-window mean for every replay; stream 0 is the real order."""
    real = tomllib.loads((CONFIGS / "real_data_study.toml").read_text())["replay"]
    x, y = design(electricity.load())
    orders = [np.arange(len(y))]
    orders += [np.random.default_rng([real["seed"], k]).permutation(len(y)) for k in range(real["shuffles"])]
    means, futures, halves = [], [], []
    for i in orders:
        xs, ys = x[i], y[i]
        rows = []
        for t in retrain_times(len(ys), real):
            lag, train_rows = real["champion_lag"], real["train_rows"]
            champion = fit(xs[t - lag - train_rows : t - lag], ys[t - lag - train_rows : t - lag])
            candidate = fit(xs[t - train_rows : t], ys[t - train_rows : t])
            part = slice(t, t + real["holdout_rows"] + real["future_rows"])
            diff = log_losses(ys[part], candidate.predict(xs[part])) - log_losses(
                ys[part], champion.predict(xs[part]))
            mean, half = bounds(diff[: real["holdout_rows"]], config["methods"], config["gate"]["alpha"])
            rows.append((mean, diff[real["holdout_rows"] :].mean(), half))
        means.append([r[0] for r in rows])
        futures.append([r[1] for r in rows])
        halves.append([r[2] for r in rows])
        print(f"intervals: electricity order {len(means)} of {len(orders)}", flush=True)
    return {"real_mean": np.array(means), "real_future": np.array(futures), "real_half": np.array(halves)}


def run(config, workers):
    return {**synthetic_part(config), **real_part(config)}


def choose(config, coverage, median_half):
    """The selection rule of the plan."""
    s = config["synthetic"]
    names = list(config["methods"])
    base = s["rhos"].index(0.0)
    worst = {n: min(coverage[s["rhos"].index(r), j] for r in s["selection_rhos"])
             for j, n in enumerate(names) if coverage[base, j] >= 0.96}
    if not worst:
        return None
    best = max(worst.values())
    tied = [n for n, w in worst.items() if w >= best - mc_se(best, s["trials"])]
    a = s["rhos"].index(max(s["selection_rhos"]))
    return min(tied, key=lambda n: median_half[a, names.index(n)])


def summarise(config, raw):
    s, names = config["synthetic"], list(config["methods"])
    truth = float(raw["synthetic_truth"])
    coverage = (raw["synthetic_mean"][..., None] + raw["synthetic_half"] >= truth).mean(axis=1)
    median_half = np.median(raw["synthetic_half"], axis=1)
    synthetic = [
        {"rho": rho, "method": n, "coverage": float(coverage[a, j]),
         "mc_se": mc_se(coverage[a, j], s["trials"]), "median_half_width": float(median_half[a, j])}
        for a, rho in enumerate(s["rhos"]) for j, n in enumerate(names)
    ]
    chosen = choose(config, coverage, median_half)

    margin = config["gate"]["log_loss_margin"]
    real = []
    for order, which in (("real", slice(0, 1)), ("shuffled", slice(1, None))):
        mean, future = raw["real_mean"][which].ravel(), raw["real_future"][which].ravel()
        half = raw["real_half"][which].reshape(mean.size, len(names))
        columns = {n: half[:, j] for j, n in enumerate(names)}
        if chosen:
            columns["chosen_times_sqrt2"] = half[:, names.index(chosen)] * np.sqrt(2)
        for n, h in columns.items():
            passed = mean + h <= margin
            real.append({
                "order": order, "method": n, "replays": int(mean.size),
                "next_window_above_bound": float((future > mean + h).mean()),
                "passed": int(passed.sum()),
                "passed_then_regressed": float((future[passed] > margin).mean()) if passed.any() else None,
                "median_half_width_over_per_row": float(np.median(h / half[:, names.index("per_row")])),
            })
    primary = next((r for r in real if r["order"] == "real" and r["method"] == chosen), None)
    fixed = bool(primary and primary["passed_then_regressed"] is not None
                 and primary["next_window_above_bound"] <= 0.12 and primary["passed_then_regressed"] <= 0.05)
    return {
        "data": "synthetic (coverage) and real (Electricity, OpenML dataset 151)",
        "true_difference": truth, "chosen": chosen, "problem_fixed": fixed,
        "synthetic": synthetic, "real": real,
    }


if __name__ == "__main__":
    main("interval_study.toml", run, summarise, __doc__)
