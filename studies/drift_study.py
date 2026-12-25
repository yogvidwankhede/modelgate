"""False-alarm rate and detection delay of each drift detector.

Each stream draws its own reference of 10,000 rows, then 100 windows. From window 20 the
distribution changes. Thresholds are set on one set of stable streams so that each detector has a
5% chance of any alarm in 100 windows, then everything is measured on different streams.
"""

from multiprocessing import Pool

import numpy as np

from modelgate.drift import CUSUM, DETECTORS, PSI, calibrate
from modelgate.stats import log_losses
from studies.common import args, mc_se, save, sigmoid

REFERENCE, HORIZON, ONSET, RAMP = 10_000, 100, 20, 50


def scenario_window(rng, scenario, t, n):
    x = rng.standard_normal(n)
    if t < ONSET or scenario == "stable":
        return x
    kind, size = scenario.split(":")
    size = float(size)
    if kind == "mean":
        return x + size
    if kind == "scale":
        return x * size
    if kind == "ramp":
        return x + size * min(1.0, (t - ONSET + 1) / RAMP)
    # "bimodal": two humps with the same mean and variance as the reference
    return np.sqrt(1 - size**2) * x + size * rng.choice([-1.0, 1.0], n)


def stream_scores(task):
    """Scores of every detector for one stream: (detectors, windows)."""
    scenario, window, seed = task
    rng = np.random.default_rng(seed)
    reference = rng.standard_normal(REFERENCE)
    detectors = [make(reference) for make in DETECTORS.values()]
    out = np.empty((len(detectors), HORIZON))
    for t in range(HORIZON):
        x = scenario_window(rng, scenario, t, window)
        out[:, t] = [d.update(x) for d in detectors]
    return out


def scores(pool, scenario, window, streams, first_seed):
    return np.stack(pool.map(stream_scores, [(scenario, window, first_seed + i) for i in range(streams)]))


def summarise(s, threshold):
    alarms = s > threshold
    early = alarms[:, :ONSET].any(axis=1)
    after = alarms[~early, ONSET:]
    hit = after.any(axis=1)
    delay = after.argmax(axis=1)[hit] + 1
    return {
        "detected": round(float(hit.mean()), 4),
        "detected_within_10": round(float((hit & (after.argmax(axis=1) < 10)).mean()), 4),
        "median_delay_windows": float(np.median(delay)) if hit.any() else None,
    }


def concept_stream(task):
    """Inputs never change; the true weight on x0 falls from 1.2 to `after` at the onset."""
    after, window, seed = task
    rng = np.random.default_rng(seed)
    weights = np.array([1.2, -0.8, 0.5])

    def batch(n, w0):
        x = rng.standard_normal((n, 3))
        y = (rng.random(n) < sigmoid(x @ np.array([w0, -0.8, 0.5]))).astype(int)
        return x, log_losses(y, sigmoid(x @ weights))

    x_ref, loss_ref = batch(REFERENCE, 1.2)
    input_psi, loss_cusum = PSI(x_ref[:, 0]), CUSUM(loss_ref)
    out = np.empty((2, HORIZON))
    for t in range(HORIZON):
        x, loss = batch(window, after if t >= ONSET else 1.2)
        out[0, t], out[1, t] = input_psi.update(x[:, 0]), loss_cusum.update(loss)
    return out


def calibrate_check(task):
    """Does `modelgate.drift.calibrate` on one reference give the false-alarm rate it claims?"""
    name, window, resample, seed = task
    rng = np.random.default_rng(seed)
    reference = rng.standard_normal(REFERENCE)
    threshold = calibrate(name, reference, window, HORIZON, 0.05, runs=200, seed=seed,
                          resample_reference=resample)
    detector = DETECTORS[name](reference)
    return bool(max(detector.update(rng.standard_normal(window)) for _ in range(HORIZON)) > threshold)


def main():
    a = args(__doc__)
    streams = 8 if a.quick else 1000
    checks = 4 if a.quick else 100
    names = list(DETECTORS)
    scenarios = ["mean:0.05", "mean:0.1", "mean:0.25", "scale:1.1", "scale:1.25", "ramp:0.25", "bimodal:0.9"]
    out = {"reference_rows": REFERENCE, "horizon_windows": HORIZON, "onset_window": ONSET,
           "ramp_windows": RAMP, "streams": streams, "target_false_alarm_rate": 0.05,
           "max_mc_se": round(mc_se(0.5, streams), 4), "calibrated": [], "psi_rule_of_thumb": []}
    with Pool(a.workers) as pool:
        for window in [500] if a.quick else [200, 1000]:
            null = scores(pool, "stable", window, streams, 1_000)
            threshold = np.quantile(null.max(axis=2), 0.95, axis=0)
            held_out = scores(pool, "stable", window, streams, 200_000)
            block = {
                "window_rows": window,
                "thresholds": dict(zip(names, np.round(threshold, 5).tolist(), strict=True)),
                "false_alarm_rate_held_out": {
                    n: float((held_out[:, i].max(axis=1) > threshold[i]).mean()) for i, n in enumerate(names)
                },
                "scenarios": {},
            }
            for k, scenario in enumerate(scenarios):
                s = scores(pool, scenario, window, streams, 400_000 + 10_000 * k)
                block["scenarios"][scenario] = {
                    n: summarise(s[:, i], threshold[i]) for i, n in enumerate(names)
                }
                print(window, scenario, block["scenarios"][scenario], flush=True)
            out["calibrated"].append(block)

        i = names.index("psi")
        for window in [100] if a.quick else [50, 100, 200, 1000]:
            null = scores(pool, "stable", window, streams, 700_000)[:, i]
            shifted = scores(pool, "mean:0.25", window, streams, 710_000)[:, i]
            for limit in [0.1, 0.25]:
                out["psi_rule_of_thumb"].append({
                    "window_rows": window, "threshold": limit,
                    "false_alarm_per_window": round(float((null > limit).mean()), 5),
                    "any_false_alarm_in_100": float((null > limit).any(axis=1).mean()),
                    "mean_shift_0.25_windows_flagged": round(float((shifted[:, ONSET:] > limit).mean()), 5),
                })
                print(out["psi_rule_of_thumb"][-1], flush=True)

        out["concept_drift"] = []
        for window in [500]:
            null = np.stack(pool.map(concept_stream, [(1.2, window, i) for i in range(streams)]))
            limit = np.quantile(null.max(axis=2), 0.95, axis=0)
            for after in [0.9, 0.6]:
                s = np.stack(pool.map(concept_stream, [(after, window, 50_000 + i) for i in range(streams)]))
                out["concept_drift"].append({
                    "window_rows": window, "x0_weight_before": 1.2, "x0_weight_after": after,
                    "input_psi": summarise(s[:, 0], limit[0]), "loss_cusum": summarise(s[:, 1], limit[1]),
                })
                print(out["concept_drift"][-1], flush=True)

        out["calibrate_function"] = []
        for name in names:
            row = {"detector": name, "window_rows": 500, "references": checks}
            for key, resample in [("fixed_reference", False), ("resampled_reference", True)]:
                tasks = [(name, 500, resample, 900_000 + i) for i in range(checks)]
                rate = float(np.mean(pool.map(calibrate_check, tasks)))
                row[key] = {"false_alarm_rate": round(rate, 4), "mc_se": round(mc_se(rate, checks), 4)}
            out["calibrate_function"].append(row)
            print(row, flush=True)
    save("drift_study", out, a.quick)


if __name__ == "__main__":
    main()
