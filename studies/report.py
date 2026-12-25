"""Render the tables in README.md from results/*.json, so the two cannot disagree.

    python -m studies.report          rewrite README.md
    python -m studies.report --check  fail if README.md is out of date
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def pct(v):
    return f"{100 * v:.1f}%"


def gates():
    d = load("gate_study")
    rows = [[f"{r['true_log_loss_rise'] + 0.0:+.4f}", f"{r['holdout_rows']:,}",
             pct(r["pass_rate"]["old_point_estimate"]), pct(r["pass_rate"]["interval_log_loss"]),
             pct(r["pass_rate"]["interval_auc_and_log_loss"])] for r in d["results"]]
    head = ["True log-loss rise", "Holdout rows", "Point estimate (old rule)", "Interval, log loss",
            "Interval, log loss + AUC"]
    note = (f"Share of {d['config']['sampling']['trials']:,} sampled holdouts that passed. "
            f"Margin {d['config']['gate']['log_loss_margin']}; "
            f"Monte Carlo standard error at most "
            f"{pct(max(r['max_mc_se'] for r in d['results']))}.")
    return table(head, rows) + "\n\n" + note


def calibration():
    d = load("gate_study")
    rows = [[r["logit_stretch"], f"{r['true_ece_rise']:+.4f}", f"{r['holdout_rows']:,}", pct(r["pass_rate"])]
            for r in d["calibration"]]
    settings = d["config"]
    note = (f"{settings['calibration']['trials']} holdouts per row; margin {settings['gate']['ece_margin']}; "
            f"Monte Carlo standard error at most {pct(d['calibration'][0]['max_mc_se'])}.")
    return table(["Logit stretch", "True ECE rise", "Holdout rows", "Passed"], rows) + "\n\n" + note


def sequential():
    d = load("sequential_study")
    rows = []
    for r in d["results"]:
        for key, label in [("fixed_z", "fixed-sample z"), ("confidence_sequence", "confidence sequence")]:
            s = r[key]
            med = s["median_labels_to_abort"], s["median_labels_to_promote"]
            rows.append([f"{r['true_log_loss_rise'] + 0.0:+.3f}", label, pct(s["abort_rate"]),
                         pct(s["promote_rate"]), pct(s["undecided_rate"]),
                         *("-" if m is None else f"{m:,.0f}" for m in med)])
    head = ["True rise", "Bound", "Aborted", "Promoted", "Undecided", "Median labels to abort",
            "Median labels to promote"]
    m = d["config"]["monitoring"]
    note = (f"{m['streams']:,} streams of up to {m['horizon_labels']:,} labels, checked every "
            f"{m['look_every']} from {m['min_labels']}. Margin {m['margin']}. "
            f"Monte Carlo standard error at most {pct(d['max_mc_se'])}.")
    return table(head, rows) + "\n\n" + note


def drift():
    d = load("drift_study")
    out = []
    for block in d["calibrated"]:
        names = list(block["thresholds"])
        rows = [["false alarm (held out)", *(pct(block["false_alarm_rate_held_out"][n]) for n in names)]]
        for scenario, result in block["scenarios"].items():
            cells = []
            for n in names:
                r = result[n]
                delay = r["median_delay_windows"]
                cells.append(pct(r["detected"]) + ("" if delay is None else f" / {delay:g}"))
            rows.append([scenario, *cells])
        out.append(f"Window of {block['window_rows']:,} rows:\n\n" + table(["Scenario", *names], rows))
    stream, detection = d["config"]["stream"], d["config"]["detection"]
    after = stream["horizon_windows"] - stream["onset_window"]
    note = (f"Cells are detection probability within {after} windows of the change / median windows "
            f"to detect. {detection['streams']:,} streams per cell, reference of "
            f"{stream['reference_rows']:,} rows, Monte Carlo standard error at most "
            f"{pct(d['max_mc_se'])}.")
    return "\n\n".join(out) + "\n\n" + note


def psi_rule():
    d = load("drift_study")
    rows = [[f"{r['window_rows']:,}", r["threshold"], pct(r["any_false_alarm_in_100"]),
             pct(r["mean_shift_0.25_windows_flagged"])] for r in d["psi_rule_of_thumb"]]
    head = ["Window rows", "PSI threshold", "Any false alarm in 100 stable windows",
            "Windows flagged after a 0.25 sd mean shift"]
    return table(head, rows)


def concept():
    d = load("drift_study")
    rows = [[f"{r['x0_weight_before']} to {r['x0_weight_after']}", pct(r["input_psi"]["detected"]),
             pct(r["loss_cusum"]["detected"]), f"{r['loss_cusum']['median_delay_windows']:g}"]
            for r in d["concept_drift"]]
    head = ["True weight on x0", "Detected by PSI on x0", "Detected by CUSUM on loss",
            "Median windows, loss CUSUM"]
    return table(head, rows)


def calibrate_fn():
    d = load("drift_study")
    keys = ["fixed_reference", "resampled_reference"]
    rows = [[r["detector"], *(f"{pct(r[k]['false_alarm_rate'])} ± {pct(r[k]['mc_se'])}" for k in keys)]
            for r in d["calibrate_function"]]
    head = ["Detector", "Fixed reference (first version)", "Resampled reference (current)"]
    note = f"{d['calibrate_function'][0]['references']} independent references per cell; target 5%."
    return table(head, rows) + "\n\n" + note


def real_gates():
    d = load("real_data_study")
    names = {"old_point_estimate": "point estimate (old rule)", "interval_log_loss": "interval, log loss",
             "day_block_log_loss": "interval, log loss, whole days", "full_gate": "full gate"}
    rows = [[r["order"], names[r["rule"]], f"{r['passed']} of {r['replays']}",
             "-" if r["passed_then_regressed"] is None else pct(r["passed_then_regressed"]),
             "-" if r["blocked_then_fine"] is None else pct(r["blocked_then_fine"])]
            for r in d["decisions"]]
    head = ["Row order", "Rule", "Passed", "Passed, then regressed", "Blocked, then fine"]
    base = {r["order"]: pct(r["share_of_replays_regressed"]) for r in d["intervals"]}
    note = (f"\"Regressed\" means the candidate's log loss over the following four weeks was worse than "
            f"the champion's by more than {d['config']['gate']['log_loss_margin']}. Across all replays, "
            f"whatever the gate said, that happened in {base['real']} (real order) and "
            f"{base['shuffled']} (shuffled).")
    return table(head, rows) + "\n\n" + note


def real_intervals():
    d = load("real_data_study")
    rows = [[r["order"], f"{r['median_day_block_over_iid_se']:.2f}",
             pct(r["future_above_iid_upper_bound"]), pct(r["future_above_day_block_upper_bound"])]
            for r in d["intervals"]]
    head = ["Row order", "Whole-day / per-row standard error (median)",
            "Next weeks above per-row upper bound", "Above whole-day upper bound"]
    return table(head, rows)


def real_drift():
    d = load("real_data_study")
    rows = [[r["signal"], r["detector"], r["first_alarm_window"] or "-",
             pct(r["share_of_windows_alarming"]), pct(r["shuffled_streams_with_any_alarm"])]
            for r in d["monitoring"]]
    settings = d["config"]["drift"]
    head = ["Signal", "Detector", "First alarm (week)", "Weeks over threshold, real order",
            "Shuffled streams with any alarm"]
    note = (f"{d['monitoring'][0]['windows']} weekly windows; thresholds calibrated for a "
            f"{pct(settings['false_alarm_rate'])} chance of any alarm over all of them; "
            f"{settings['shuffles']} shuffled streams.")
    return table(head, rows) + "\n\n" + note


SECTIONS = {"real_gates": real_gates, "real_intervals": real_intervals, "real_drift": real_drift,
            "gates": gates, "calibration": calibration, "sequential": sequential, "drift": drift,
            "psi_rule": psi_rule, "concept": concept, "calibrate_fn": calibrate_fn}


def render(text):
    for name, build in SECTIONS.items():
        start, end = f"<!-- results:{name} -->", f"<!-- /results:{name} -->"
        head, rest = text.split(start)
        _, tail = rest.split(end)
        text = f"{head}{start}\n{build()}\n{end}{tail}"
    return text


def main():
    readme = ROOT / "README.md"
    old = readme.read_text()
    new = render(old)
    if "--check" in sys.argv:
        if new != old:
            sys.exit("README.md is out of date: run python -m studies.report")
    else:
        readme.write_text(new)


if __name__ == "__main__":
    main()
