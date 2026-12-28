"""Render the tables in README.md from results/*.json, so the two cannot disagree.

    python -m studies.report          rewrite README.md
    python -m studies.report --check  fail if README.md is out of date
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = (ROOT / "README.md", ROOT / "docs" / "RESEARCH.md")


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


def headline():
    gate = load("gate_study")["results"]
    at_margin = {r["holdout_rows"]: r["pass_rate"] for r in gate
                 if round(r["true_log_loss_rise"], 4) == 0.005}
    equal = next(r for r in gate if r["holdout_rows"] == 1000 and abs(r["true_log_loss_rise"]) < 1e-4)
    canary = next(r for r in load("sequential_study")["results"] if round(r["true_log_loss_rise"], 4) == 0.01)

    def wrong(bound):
        return pct(canary[bound]["abort_rate"] + canary[bound]["promote_rate"])

    real = load("real_data_study")
    passed = [r for r in real["decisions"] if r["order"] == "real"]
    control = [r for r in real["decisions"] if r["order"] == "shuffled"]
    spread = {r["order"]: r["median_day_block_over_iid_se"] for r in real["intervals"]}
    blocked = {r["method"]: r["next_window_above_bound"]
               for r in load("interval_study")["real"] if r["order"] == "real"}

    def above(method):
        return pct(blocked[method])

    def span(rows):
        values = [100 * r["passed_then_regressed"] for r in rows]
        return f"{min(values):.0f}% to {max(values):.0f}%"

    rows = [
        ["Synthetic", "A candidate exactly at the harm margin gets promoted (1,000 / 5,000 rows)",
         f"old point-estimate rule {pct(at_margin[1000]['old_point_estimate'])} / "
         f"{pct(at_margin[5000]['old_point_estimate'])}; interval gate "
         f"{pct(at_margin[1000]['interval_auc_and_log_loss'])} / "
         f"{pct(at_margin[5000]['interval_auc_and_log_loss'])}"],
        ["Synthetic", "The price: an equally good candidate passes on 1,000 rows",
         f"old rule {pct(equal['pass_rate']['old_point_estimate'])}; interval gate "
         f"{pct(equal['pass_rate']['interval_auc_and_log_loss'])}"],
        ["Synthetic", "A borderline canary, watched continuously, gets a (wrong) verdict",
         f"fixed-sample bound {wrong('fixed_z')}; confidence sequence {wrong('confidence_sequence')}"],
        ["Real", "A candidate that passed still regresses over the next four weeks",
         f"{span(passed)} in time order; {span(control)} on shuffled rows"],
        ["Real", "Standard error treating whole days as independent, against per row",
         f"{spread['real']:.1f} times larger in time order; {spread['shuffled']:.1f} shuffled"],
        ["Real", "Next four weeks worse than the log-loss upper bound (about 8% if order did not matter)",
         f"per row {above('per_row')}; optional one-week blocks {above('block_336')}"],
    ]
    note = ("Real data is one public stream (Electricity, 1996 to 1998), with overlapping replays. "
            "The last three rows say the default intervals are too narrow on data like that, and that "
            "widening them for dependence helps without closing the gap.")
    return table(["Data", "Question", "Result"], rows) + "\n\n" + note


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


def interval_coverage():
    d = load("interval_study")
    names = list(d["config"]["methods"])
    cells = {(r["rho"], r["method"]): r for r in d["synthetic"]}
    rows = []
    for rho in d["config"]["synthetic"]["rhos"]:
        rows.append([f"{rho:g}", *(pct(cells[rho, n]["coverage"]) for n in names)])
    base = cells[0.0, "per_row"]["median_half_width"]
    rows.append(["width at 0, against per row",
                 *(f"{cells[0.0, n]['median_half_width'] / base:.2f}" for n in names)])
    note = (f"Share of {d['config']['synthetic']['trials']:,} holdouts whose log-loss upper bound was at or "
            f"above the true difference; nominal 97.5%. Chosen by the plan's rule: {d['chosen']}.")
    return table(["Correlation (rho)", *names], rows) + "\n\n" + note


def interval_real():
    d = load("interval_study")
    rows = [[r["order"], r["method"], pct(r["next_window_above_bound"]), f"{r['passed']} of {r['replays']}",
             "-" if r["passed_then_regressed"] is None else pct(r["passed_then_regressed"]),
             f"{r['median_half_width_over_per_row']:.2f}"] for r in d["real"]]
    head = ["Row order", "Method", "Next weeks above bound", "Passed", "Passed, then regressed",
            "Width against per row"]
    primary = next(r for r in d["real"] if r["order"] == "real" and r["method"] == d["chosen"])
    note = (f"Primary method {d['chosen']}: {pct(primary['next_window_above_bound'])} above the bound "
            f"(target at most 12%) and {pct(primary['passed_then_regressed'])} of passes regressed "
            f"(target at most 5%), so by the plan's criteria the problem is "
            f"{'fixed' if d['problem_fixed'] else 'not fixed'}.")
    return table(head, rows) + "\n\n" + note


def experiment(folder, name):
    return load(f"experiments/{folder}/{name}")


def exp_reference():
    base, small = load("drift_study"), experiment("small_reference", "drift_small_reference")
    detectors = list(base["calibrated"][0]["thresholds"])
    rows = []
    for label, d in [("10,000", base), ("1,000", small)]:
        block = d["calibrated"][0]  # 200-row windows
        rows.append([label, "false alarm (held out)",
                     *(pct(block["false_alarm_rate_held_out"][n]) for n in detectors)])
        rows.append([label, "detects mean:0.1",
                     *(pct(block["scenarios"]["mean:0.1"][n]["detected"]) for n in detectors)])
        for key, title in [("fixed_reference", "calibrate, fixed reference"),
                           ("resampled_reference", "calibrate, resampled")]:
            rows.append([label, title, *(pct(r[key]["false_alarm_rate"]) for r in d["calibrate_function"])])
    note = ("Window of 200 rows for the first two rows of each block and 500 for `calibrate` "
            "(100 references each); target false-alarm rate 5%.")
    return table(["Reference rows", "Measured", *detectors], rows) + "\n\n" + note


def exp_charts():
    d = experiment("chart_parameters", "drift_chart_parameters")
    charts = [("cusum_k025", "CUSUM 0.25"), ("cusum", "CUSUM 0.5"), ("cusum_k100", "CUSUM 1.0"),
              ("ewma_w005", "EWMA 0.05"), ("ewma", "EWMA 0.2"), ("ewma_w050", "EWMA 0.5")]
    rows = []
    for block in d["calibrated"]:
        window = f"{block['window_rows']:,}"
        rows.append([window, "false alarm",
                     *(pct(block["false_alarm_rate_held_out"][n]) for n, _ in charts)])
        for scenario in ("mean:0.05", "mean:0.1", "mean:0.25"):
            cells = block["scenarios"][scenario]
            rows.append([window, scenario, *(
                f"{pct(cells[n]['detected'])} / {cells[n]['median_delay_windows']:g}" for n, _ in charts)])
    note = ("Detection probability / median windows to detect. The number after each chart is the "
            "CUSUM slack or EWMA weight; 0.5 and 0.2 are the defaults.")
    return table(["Window rows", "Scenario", *(label for _, label in charts)], rows) + "\n\n" + note


def exp_sequential():
    runs = [("from 500, every 100, to 20,000 (base)", load("sequential_study")),
            ("from 30, every 10, to 2,000", experiment("early_looks", "sequential_early_looks")),
            ("base, mixture tuned at 500", experiment("mixture_tuning", "sequential_n_opt_500"))]
    rows = []
    for label, d in runs:
        for r in d["results"]:
            s = r["confidence_sequence"]
            med = s["median_labels_to_abort"], s["median_labels_to_promote"]
            rows.append([label, f"{r['true_log_loss_rise'] + 0.0:+.3f}", pct(s["abort_rate"]),
                         pct(s["promote_rate"]), *("-" if m is None else f"{m:,.0f}" for m in med)])
    head = ["Confidence sequence, checked", "True rise", "Aborted", "Promoted", "Median labels to abort",
            "Median labels to promote"]
    return table(head, rows) + "\n\nMargin 0.01; 4,000 streams per row."


def exp_margin():
    base = load("gate_study")["results"]
    tight = experiment("tight_margin", "gate_study")["results"]
    rows = []
    for b, t in zip(base, tight, strict=True):
        rise = round(t["true_log_loss_rise"], 4) + 0.0
        if rise in (0.0, 0.0025):
            rows.append([f"{rise:+.4f}", f"{t['holdout_rows']:,}",
                         pct(b["pass_rate"]["interval_auc_and_log_loss"]),
                         pct(t["pass_rate"]["interval_auc_and_log_loss"]),
                         pct(t["pass_rate"]["old_point_estimate"])])
    head = ["True rise", "Holdout rows", "Interval gate, margin 0.005", "Interval gate, margin 0.002",
            "Old rule, log-loss margin 0.002"]
    return table(head, rows)


SECTIONS = {
    "exp_reference": exp_reference, "exp_charts": exp_charts, "exp_sequential": exp_sequential,
    "exp_margin": exp_margin, "interval_coverage": interval_coverage, "interval_real": interval_real,
    "headline": headline, "real_gates": real_gates, "real_intervals": real_intervals,
    "real_drift": real_drift, "gates": gates, "calibration": calibration, "sequential": sequential,
    "drift": drift, "psi_rule": psi_rule, "concept": concept, "calibrate_fn": calibrate_fn,
}


def render(text):
    for name, build in SECTIONS.items():
        if f"<!-- results:{name} -->" not in text:
            continue
        start, end = f"<!-- results:{name} -->", f"<!-- /results:{name} -->"
        head, rest = text.split(start)
        _, tail = rest.split(end)
        text = f"{head}{start}\n{build()}\n{end}{tail}"
    return text


def main():
    stale = []
    for path in DOCS:
        old = path.read_text()
        new = render(old)
        if new != old:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(new)
    if "--check" in sys.argv and stale:
        sys.exit(f"{', '.join(stale)} out of date: run python -m studies.report")


if __name__ == "__main__":
    main()
