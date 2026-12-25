"""Replay the gates and drift detectors on the public Electricity stream.

Gates: every week a candidate is retrained on the latest window and compared with a champion
trained earlier, on the labels of the following four weeks. The four weeks after that show what
would have happened. There is no ground truth on real data, only "what came next", and weekly
replays overlap, so the rates describe this one stream and carry no confidence intervals.

The same replay on shuffled rows is the control: there the rows are exchangeable, so anything
that differs between the two comes from the order of the data.

Drift: a model is fitted on the first window, thresholds are calibrated on it, and each later
window of its score (and of one input) is scored, in the real order and in shuffled orders.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from modelgate import drift
from modelgate.gates import GatePolicy, evaluate
from modelgate.models import EvalSet, LinearModel
from modelgate.stats import delong, log_losses
from studies import electricity
from studies.common import main

DAY = electricity.ROWS_PER_DAY
FEATURES = ("period_sin", "period_cos", *(f"day{d}" for d in range(2, 8)),
            "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer")
STATISTICS = ("rise", "iid_se", "day_block_se", "auc_drop", "future_rise", "future_auc_drop",
              "full_gate")


def design(columns):
    angle = 2 * np.pi * columns["period"]
    cols = [np.sin(angle), np.cos(angle), *(columns["day"] == d for d in range(2, 8)),
            *(columns[name] for name in FEATURES[8:])]
    return np.column_stack(cols).astype(float), columns["class"].astype(int)


def fit(x, y):
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-9] = 1.0  # the Victoria columns are constant early on
    m = LogisticRegression(max_iter=2000).fit((x - mean) / scale, y)
    return LinearModel(FEATURES, mean, scale, m.coef_[0], float(m.intercept_[0]))


def day_block_se(diff):
    """Standard error of the mean treating whole days, not rows, as the independent units."""
    if len(diff) % DAY:
        raise ValueError("holdout must be a whole number of days")
    daily = diff.reshape(-1, DAY).mean(axis=1)
    return float(daily.std(ddof=1) / np.sqrt(len(daily)))


def retrain_times(n, replay):
    first = replay["train_rows"] + replay["champion_lag"]
    last = n - replay["holdout_rows"] - replay["future_rows"]
    return range(first, last + 1, replay["step_rows"])


def one_retrain(x, y, t, replay, policy):
    train, lag = replay["train_rows"], replay["champion_lag"]
    champion = fit(x[t - lag - train : t - lag], y[t - lag - train : t - lag])
    candidate = fit(x[t - train : t], y[t - train : t])
    hold = slice(t, t + replay["holdout_rows"])
    future = slice(hold.stop, hold.stop + replay["future_rows"])
    out = {}
    for prefix, part in (("", hold), ("future_", future)):
        p_old, p_new = champion.predict(x[part]), candidate.predict(x[part])
        diff = log_losses(y[part], p_new) - log_losses(y[part], p_old)
        auc = delong(y[part], np.stack([p_old, p_new])).auc
        out[f"{prefix}rise"], out[f"{prefix}auc_drop"] = diff.mean(), auc[0] - auc[1]
        if not prefix:
            out["iid_se"] = diff.std(ddof=1) / np.sqrt(len(diff))
            out["day_block_se"] = day_block_se(diff)
    data = EvalSet(FEATURES, x[hold], y[hold])
    out["full_gate"] = evaluate(candidate, champion, data, policy).passed
    return out


def replay_stream(task):
    x, y, config = task
    replay, gate = config["replay"], config["gate"]
    policy = GatePolicy(alpha=gate["alpha"], log_loss_margin=gate["log_loss_margin"],
                        bootstrap_resamples=gate["bootstrap_resamples"])
    rows = [one_retrain(x, y, t, replay, policy) for t in retrain_times(len(y), replay)]
    return {k: np.array([r[k] for r in rows], dtype=float) for k in STATISTICS}


def drift_stream(task):
    """Calibrate on the first window of one ordering and score every later window."""
    x, y, settings, train_rows, seed = task
    model = fit(x[:train_rows], y[:train_rows])
    size = settings["window_rows"]
    windows = (len(y) - train_rows) // size
    scores = np.empty((len(settings["signals"]), len(drift.DETECTORS), windows))
    thresholds = np.empty(scores.shape[:2])
    for a, signal in enumerate(settings["signals"]):
        values = model.predict(x) if signal == "score" else x[:, FEATURES.index(signal)]
        reference = values[:train_rows]
        for b, (name, build) in enumerate(drift.DETECTORS.items()):
            thresholds[a, b] = drift.calibrate(
                name, reference, size, windows, settings["false_alarm_rate"],
                settings["calibration_runs"], seed)
            detector = build(reference)
            for w in range(windows):
                start = train_rows + w * size
                scores[a, b, w] = detector.update(values[start : start + size])
    return scores, thresholds


def order(n, seed, k):
    return np.random.default_rng([seed, k]).permutation(n)


def run(config, workers):
    x, y = design(electricity.load())
    replay, settings = config["replay"], config["drift"]
    seed, train = replay["seed"], replay["train_rows"]
    streams = [(x, y, config)]
    for k in range(replay["shuffles"]):
        i = order(len(y), seed, k)
        streams.append((x[i], y[i], config))
    drifts = [(x, y, settings, train, seed)]
    for k in range(settings["shuffles"]):
        i = order(len(y), seed, k)
        drifts.append((x[i], y[i], settings, train, seed))
    with ProcessPoolExecutor(workers) as pool:
        replays = list(pool.map(replay_stream, streams))
        print("real data: gate replays done", flush=True)
        monitored = list(pool.map(drift_stream, drifts))
    raw = {k: np.stack([r[k] for r in replays]) for k in STATISTICS}  # stream 0 is the real order
    raw["drift_scores"] = np.stack([s for s, _ in monitored])
    raw["drift_thresholds"] = np.stack([t for _, t in monitored])
    raw["label_repeats"] = np.array(float((y[1:] == y[:-1]).mean()))
    raw["rows"] = np.array(len(y))
    return raw


def rules(raw, gate):
    z = float(norm.ppf(1 - gate["alpha"]))
    margin = gate["log_loss_margin"]
    return {
        "old_point_estimate": (raw["rise"] <= margin) & (raw["auc_drop"] <= gate["old_auc_margin"]),
        "interval_log_loss": raw["rise"] + z * raw["iid_se"] <= margin,
        "day_block_log_loss": raw["rise"] + z * raw["day_block_se"] <= margin,
        "full_gate": raw["full_gate"].astype(bool),
    }


def share(flags):
    return float(flags.mean()) if flags.size else None


def summarise(config, raw):
    gate, settings = config["gate"], config["drift"]
    margin, z = gate["log_loss_margin"], float(norm.ppf(1 - gate["alpha"]))
    streams = {"real": slice(0, 1), "shuffled": slice(1, None)}
    decisions, intervals = [], []
    for order_name, which in streams.items():
        part = {k: raw[k][which].ravel() for k in STATISTICS}
        regressed = part["future_rise"] > margin
        for rule, passed in rules(part, gate).items():
            decisions.append({
                "order": order_name, "rule": rule, "replays": int(passed.size),
                "passed": int(passed.sum()),
                "passed_then_regressed": share(regressed[passed]),
                "blocked_then_fine": share(~regressed[~passed]),
            })
        entry = {"order": order_name, "share_of_replays_regressed": share(regressed),
                 "median_day_block_over_iid_se": float(np.median(part["day_block_se"] / part["iid_se"]))}
        for kind in ("iid", "day_block"):
            bound = part["rise"] + z * part[f"{kind}_se"]
            entry[f"future_above_{kind}_upper_bound"] = share(part["future_rise"] > bound)
        intervals.append(entry)

    scores, thresholds = raw["drift_scores"], raw["drift_thresholds"]
    alarms = scores > thresholds[..., None]
    monitoring = []
    for a, signal in enumerate(settings["signals"]):
        for b, name in enumerate(drift.DETECTORS):
            real, null = alarms[0, a, b], alarms[1:, a, b]
            monitoring.append({
                "signal": signal, "detector": name, "windows": int(real.size),
                "first_alarm_window": int(np.argmax(real)) + 1 if real.any() else None,
                "share_of_windows_alarming": float(real.mean()),
                "shuffled_streams_with_any_alarm": float(null.any(axis=1).mean()),
            })
    return {
        "data": "real: Electricity (Elec2), OpenML dataset 151",
        "rows": int(raw["rows"]),
        "label_same_as_previous_row": float(raw["label_repeats"]),
        "decisions": decisions, "intervals": intervals, "monitoring": monitoring,
    }


if __name__ == "__main__":
    main("real_data_study.toml", run, summarise, __doc__)
