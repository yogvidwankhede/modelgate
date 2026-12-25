"""False-alarm rate and detection delay of each drift detector, on synthetic streams.

Each stream draws its own reference, then a series of windows. From the onset window the
distribution changes. Thresholds are set on one set of stable streams so that each detector has
the target chance of any alarm over the horizon, then everything is measured on other streams.

To add a change, add a function to SCENARIOS. To add a detector, register it in
`modelgate.drift.DETECTORS`, or configure a variant of an existing one under [variants].
"""

from functools import partial
from multiprocessing import Pool

import numpy as np

from modelgate.drift import CUSUM, DETECTORS, PSI, calibrate
from modelgate.stats import log_losses
from studies.common import main, mc_se, sigmoid


def mean_change(rng, x, size, progress):
    return x + size


def scale_change(rng, x, size, progress):
    return x * size


def ramp_change(rng, x, size, progress):
    return x + size * min(1.0, progress)


def bimodal_change(rng, x, size, progress):
    """Two humps with the same mean and variance as the reference."""
    return np.sqrt(1 - size**2) * x + size * rng.choice([-1.0, 1.0], x.size)


# name -> change(rng, standard normal window, size, windows since onset / ramp length)
SCENARIOS = {"mean": mean_change, "scale": scale_change, "ramp": ramp_change, "bimodal": bimodal_change}


def detector_factory(name, variants):
    if name in variants:
        options = dict(variants[name])
        return partial(DETECTORS[options.pop("base")], **options)
    return DETECTORS[name]


def names_of(config):
    return [*config["detection"]["detectors"], *config["variants"]]


def stream_scores(task):
    """Scores of every detector for one stream: (detectors, windows)."""
    config, scenario, window, seed = task
    stream = config["stream"]
    rng = np.random.default_rng(seed)
    reference = rng.standard_normal(stream["reference_rows"])
    detectors = [detector_factory(n, config["variants"])(reference) for n in names_of(config)]
    out = np.empty((len(detectors), stream["horizon_windows"]))
    for t in range(stream["horizon_windows"]):
        x = rng.standard_normal(window)
        if scenario != "stable" and t >= stream["onset_window"]:
            kind, size = scenario.split(":")
            progress = (t - stream["onset_window"] + 1) / stream["ramp_windows"]
            x = SCENARIOS[kind](rng, x, float(size), progress)
        out[:, t] = [d.update(x) for d in detectors]
    return out


def scores(pool, config, scenario, window, first_seed):
    tasks = [(config, scenario, window, first_seed + i) for i in range(config["detection"]["streams"])]
    return np.stack(pool.map(stream_scores, tasks))  # (streams, detectors, windows)


def first_alarm(alarms):
    """Index of the first True along the last axis, or -1."""
    return np.where(alarms.any(axis=-1), alarms.argmax(axis=-1), -1).astype(np.int16)


def concept_stream(task):
    """Inputs never change; the true weight on x0 moves to `after` at the onset."""
    config, after, seed = task
    stream, concept = config["stream"], config["concept"]
    window, before = concept["window_rows"], concept["weight_before"]
    rng = np.random.default_rng(seed)
    weights = np.array([before, -0.8, 0.5])

    def batch(n, w0):
        x = rng.standard_normal((n, 3))
        y = (rng.random(n) < sigmoid(x @ np.array([w0, -0.8, 0.5]))).astype(int)
        return x, log_losses(y, sigmoid(x @ weights))

    x_ref, loss_ref = batch(stream["reference_rows"], before)
    input_psi, loss_cusum = PSI(x_ref[:, 0]), CUSUM(loss_ref)
    out = np.empty((2, stream["horizon_windows"]))
    for t in range(stream["horizon_windows"]):
        x, loss = batch(window, after if t >= stream["onset_window"] else before)
        out[0, t], out[1, t] = input_psi.update(x[:, 0]), loss_cusum.update(loss)
    return out


def calibrate_trial(task):
    """Does `modelgate.drift.calibrate` on one reference give the false-alarm rate it claims?"""
    config, name, resample, seed = task
    check, horizon = config["calibrate_check"], config["stream"]["horizon_windows"]
    rng = np.random.default_rng(seed)
    reference = rng.standard_normal(config["stream"]["reference_rows"])
    threshold = calibrate(name, reference, check["window_rows"], horizon,
                          config["detection"]["false_alarm_rate"], runs=check["runs"], seed=seed,
                          resample_reference=resample)
    detector = DETECTORS[name](reference)
    peak = max(detector.update(rng.standard_normal(check["window_rows"])) for _ in range(horizon))
    return bool(peak > threshold)


def run(config, workers):
    detection, seeds, psi_rule = config["detection"], config["seeds"], config["psi_rule"]
    names, streams = names_of(config), detection["streams"]
    quantile = 1 - detection["false_alarm_rate"]
    raw = {}
    with Pool(workers) as pool:
        for window in detection["window_rows"]:
            null = scores(pool, config, "stable", window, seeds["null"])
            peaks = null.max(axis=2)
            threshold = np.quantile(peaks, quantile, axis=0)
            held_out = scores(pool, config, "stable", window, seeds["held_out"])
            raw[f"w{window}/null_peaks"] = peaks
            raw[f"w{window}/held_out"] = first_alarm(held_out > threshold[None, :, None])
            for k, scenario in enumerate(detection["scenarios"]):
                seed = seeds["scenario"] + seeds["scenario_step"] * k
                s = scores(pool, config, scenario, window, seed)
                raw[f"w{window}/{scenario}"] = first_alarm(s > threshold[None, :, None])
                print(f"drift: window {window} {scenario}", flush=True)

        i = names.index("psi")
        onset = config["stream"]["onset_window"]
        for window in psi_rule["window_rows"]:
            null = scores(pool, config, "stable", window, seeds["psi_null"])[:, i]
            shifted = scores(pool, config, psi_rule["shift"], window, seeds["psi_shift"])[:, i]
            for limit in psi_rule["thresholds"]:
                raw[f"psi{window}/{limit}/null"] = (null > limit).sum(axis=1).astype(np.int16)
                flagged = (shifted[:, onset:] > limit).sum(axis=1)
                raw[f"psi{window}/{limit}/shifted"] = flagged.astype(np.int16)
            print(f"drift: psi rule window {window}", flush=True)

        concept = config["concept"]
        tasks = [(config, concept["weight_before"], seeds["concept_null"] + i) for i in range(streams)]
        peaks = np.stack(pool.map(concept_stream, tasks)).max(axis=2)
        limit = np.quantile(peaks, quantile, axis=0)
        raw["concept/null_peaks"] = peaks
        for after in concept["weight_after"]:
            tasks = [(config, after, seeds["concept_shift"] + i) for i in range(streams)]
            s = np.stack(pool.map(concept_stream, tasks))
            raw[f"concept/{after}"] = first_alarm(s > limit[None, :, None])
            print(f"drift: concept {after}", flush=True)

        check = config["calibrate_check"]
        for name in detection["detectors"]:
            for key, resample in [("fixed_reference", False), ("resampled_reference", True)]:
                tasks = [(config, name, resample, seeds["calibrate"] + i) for i in range(check["references"])]
                raw[f"calibrate/{name}/{key}"] = np.array(pool.map(calibrate_trial, tasks))
            print(f"drift: calibrate {name}", flush=True)
    return raw


def detection_summary(first, onset):
    """`first` is each stream's first alarm window; alarms before the onset are excluded."""
    kept = first[(first < 0) | (first >= onset)]
    hit = kept >= 0
    after = kept - onset
    return {
        "detected": round(float(hit.mean()), 4),
        "detected_within_10": round(float((hit & (after < 10)).mean()), 4),
        "median_delay_windows": float(np.median(after[hit] + 1)) if hit.any() else None,
    }


def summarise(config, raw):
    stream, detection = config["stream"], config["detection"]
    names, onset = names_of(config), stream["onset_window"]
    out = {"max_mc_se": round(mc_se(0.5, detection["streams"]), 4), "calibrated": [],
           "psi_rule_of_thumb": [], "concept_drift": [], "calibrate_function": []}
    for window in detection["window_rows"]:
        peaks = raw[f"w{window}/null_peaks"]
        threshold = np.quantile(peaks, 1 - detection["false_alarm_rate"], axis=0)
        held_out = raw[f"w{window}/held_out"]
        out["calibrated"].append({
            "window_rows": window,
            "thresholds": dict(zip(names, np.round(threshold, 5).tolist(), strict=True)),
            "false_alarm_rate_held_out": {
                n: float((held_out[:, i] >= 0).mean()) for i, n in enumerate(names)},
            "scenarios": {
                s: {n: detection_summary(raw[f"w{window}/{s}"][:, i], onset) for i, n in enumerate(names)}
                for s in detection["scenarios"]},
        })
    psi_rule = config["psi_rule"]
    for window in psi_rule["window_rows"]:
        for limit in psi_rule["thresholds"]:
            null = raw[f"psi{window}/{limit}/null"]
            shifted = raw[f"psi{window}/{limit}/shifted"]
            out["psi_rule_of_thumb"].append({
                "window_rows": window, "threshold": limit,
                "false_alarm_per_window": round(float(null.mean() / stream["horizon_windows"]), 5),
                "any_false_alarm_in_100": float((null > 0).mean()),
                "mean_shift_0.25_windows_flagged":
                    round(float(shifted.mean() / (stream["horizon_windows"] - onset)), 5),
            })
    concept = config["concept"]
    for after in concept["weight_after"]:
        first = raw[f"concept/{after}"]
        out["concept_drift"].append({
            "window_rows": concept["window_rows"], "x0_weight_before": concept["weight_before"],
            "x0_weight_after": after, "input_psi": detection_summary(first[:, 0], onset),
            "loss_cusum": detection_summary(first[:, 1], onset),
        })
    check = config["calibrate_check"]
    for name in detection["detectors"]:
        row = {"detector": name, "window_rows": check["window_rows"], "references": check["references"]}
        for key in ("fixed_reference", "resampled_reference"):
            fired = raw[f"calibrate/{name}/{key}"]
            rate = float(fired.mean())
            row[key] = {"false_alarm_rate": round(rate, 4), "mc_se": round(mc_se(rate, len(fired)), 4)}
        out["calibrate_function"].append(row)
    return out


if __name__ == "__main__":
    main("drift_study.toml", run, summarise, __doc__)
