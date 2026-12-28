# modelgate

[![ci](https://github.com/yogvidwankhede/modelgate/actions/workflows/ci.yml/badge.svg)](https://github.com/yogvidwankhede/modelgate/actions/workflows/ci.yml)

A model registry and release controller for binary classifiers that treats "is the new model
safe to ship?" as a statistics question: confidence-bound promotion gates, shadow and canary
rollout over HTTP, a concurrency-safe SQLite registry with a hash-chained audit log, and six drift
detectors with measured error rates.

A study project, not run in production, built from established methods.

## Results in 30 seconds
<!-- results:headline -->
| Data | Question | Result |
|---|---|---|
| Synthetic | A candidate exactly at the harm margin gets promoted (1,000 / 5,000 rows) | old point-estimate rule 31.0% / 13.1%; interval gate 1.9% / 2.1% |
| Synthetic | The price: an equally good candidate passes on 1,000 rows | old rule 71.8%; interval gate 23.8% |
| Synthetic | A borderline canary, watched continuously, gets a (wrong) verdict | fixed-sample bound 36.8%; confidence sequence 2.8% |
| Real | A candidate that passed still regresses over the next four weeks | 14% to 17% in time order; 0% to 4% on shuffled rows |
| Real | Standard error treating whole days as independent, against per row | 3.4 times larger in time order; 1.0 shuffled |
| Real | Next four weeks worse than the log-loss upper bound (about 8% if order did not matter) | per row 40.9%; optional one-week blocks 12.2% |

Real data is one public stream (Electricity, 1996 to 1998), with overlapping replays. The last three rows say the default intervals are too narrow on data like that, and that widening them for dependence helps without closing the gap.
<!-- /results:headline -->

![Pass rate of the old point-estimate rule and the interval gate against the candidate's true degradation](docs/gates.svg)

## Architecture
```mermaid
flowchart LR
    op([Operator]) --> cli[CLI]
    op --> api[HTTP service]
    client([Client]) -->|predict, feedback| api
    cli --> router[Rollout router<br/>shadow and canary]
    api --> router
    router -->|paired loss per label| guard[Confidence sequence<br/>abort or allow]
    cli --> registry[Registry<br/>compare-and-swap]
    router --> registry
    registry --> gates[Promotion gates<br/>AUC, log loss, ECE, slices]
    registry --> db[(SQLite WAL<br/>versions, audit chain)]
    registry --> blobs[(Content-addressed<br/>JSON artifacts)]
```
Drift detectors are a separate library; the service does not call them.

## Quickstart
    python -m venv .venv && . .venv/bin/activate
    pip install -e ".[dev]"
    python -m modelgate.demo
    pytest

The demo ([log](results/release_cycle.json)) promotes two models, then:
1. blocks a candidate whose AUC, log loss and calibration all pass, because log loss rose by
   about 0.06 in the segment holding 20% of rows;
2. shadows a candidate that passed offline but receives a mis-signed feature live, and the guard
   aborts it after 500 labels;
3. retries with the pipeline fixed, canaries at 10% and promotes;
4. raises drift alarms, rolls back and verifies the audit chain.

Serving and operating it: [runbook](docs/RUNBOOK.md). How and why it works:
[design](docs/DESIGN.md).

## Measured behaviour

### Do the gates stop worse models?
The earlier version of this project compared point estimates (AUC drop at most 0.002, log loss
rise at most 0.005). Here each candidate's true degradation is known, so a "pass" can be judged.

<!-- results:gates -->
| True log-loss rise | Holdout rows | Point estimate (old rule) | Interval, log loss | Interval, log loss + AUC |
|---|---|---|---|---|
| -0.0025 | 1,000 | 92.8% | 68.5% | 66.6% |
| -0.0025 | 5,000 | 100.0% | 100.0% | 100.0% |
| -0.0025 | 20,000 | 100.0% | 100.0% | 100.0% |
| +0.0000 | 1,000 | 71.8% | 25.4% | 23.8% |
| +0.0000 | 5,000 | 91.5% | 83.4% | 83.2% |
| +0.0000 | 20,000 | 99.9% | 100.0% | 100.0% |
| +0.0025 | 1,000 | 49.3% | 8.4% | 7.4% |
| +0.0025 | 5,000 | 47.1% | 23.7% | 23.5% |
| +0.0025 | 20,000 | 45.9% | 72.0% | 72.0% |
| +0.0050 | 1,000 | 31.0% | 2.2% | 1.9% |
| +0.0050 | 5,000 | 13.1% | 2.2% | 2.1% |
| +0.0050 | 20,000 | 1.1% | 2.1% | 2.1% |
| +0.0075 | 1,000 | 17.8% | 0.7% | 0.5% |
| +0.0075 | 5,000 | 3.2% | 0.2% | 0.2% |
| +0.0075 | 20,000 | 0.1% | 0.1% | 0.1% |
| +0.0100 | 1,000 | 9.5% | 0.1% | 0.1% |
| +0.0100 | 5,000 | 0.5% | 0.0% | 0.0% |
| +0.0100 | 20,000 | 0.0% | 0.0% | 0.0% |

Share of 2,000 sampled holdouts that passed. Margin 0.005; Monte Carlo standard error at most 1.1%.
<!-- /results:gates -->

At a true rise equal to the margin (+0.0050), where passing is the wrong call, the point-estimate
rule passes 31% of the time on 1,000 rows and 13% on 5,000, against about 2% for the interval
gate, which is designed for 2.5%. The price is power: on 1,000 rows the interval gate rejects
about three in four candidates that are exactly as good as the champion. Size the holdout for the
margin.

Calibration check alone, for candidates that rank identically to the champion (stretch 1.0 is the
champion itself, so it passes by construction):

<!-- results:calibration -->
| Logit stretch | True ECE rise | Holdout rows | Passed |
|---|---|---|---|
| 1.0 | +0.0000 | 5,000 | 100.0% |
| 1.0 | +0.0000 | 20,000 | 100.0% |
| 1.1 | +0.0146 | 5,000 | 16.2% |
| 1.1 | +0.0146 | 20,000 | 1.2% |
| 1.2 | +0.0278 | 5,000 | 0.0% |
| 1.2 | +0.0278 | 20,000 | 0.0% |
| 1.35 | +0.0457 | 5,000 | 0.0% |
| 1.35 | +0.0457 | 20,000 | 0.0% |

400 holdouts per row; margin 0.01; Monte Carlo standard error at most 2.5%.
<!-- /results:calibration -->

### Is it safe to watch a canary continuously?

<!-- results:sequential -->
| True rise | Bound | Aborted | Promoted | Undecided | Median labels to abort | Median labels to promote |
|---|---|---|---|---|---|---|
| +0.000 | fixed-sample z | 0.0% | 100.0% | 0.0% | - | 600 |
| +0.000 | confidence sequence | 0.0% | 100.0% | 0.0% | - | 1,200 |
| +0.010 | fixed-sample z | 18.4% | 18.4% | 63.2% | 2,100 | 2,200 |
| +0.010 | confidence sequence | 1.4% | 1.5% | 97.2% | 1,900 | 4,200 |
| +0.020 | fixed-sample z | 99.8% | 0.2% | 0.0% | 1,500 | 550 |
| +0.020 | confidence sequence | 99.9% | 0.0% | 0.1% | 4,300 | 600 |
| +0.040 | fixed-sample z | 100.0% | 0.0% | 0.0% | 500 | - |
| +0.040 | confidence sequence | 100.0% | 0.0% | 0.0% | 1,000 | - |

4,000 streams of up to 20,000 labels, checked every 100 from 500. Margin 0.01. Monte Carlo standard error at most 0.8%.
<!-- /results:sequential -->

The row with a true rise equal to the margin is the one that tests error rates: every abort or
promotion there is a wrong call. The fixed-sample bound, checked repeatedly, is wrong several
times more often than intended. The confidence sequence pays for that with more labels before
deciding.

### Drift detectors
Thresholds are set so each detector has a 5% chance of any alarm over 100 stable windows, then
evaluated on fresh streams. `mean:0.1` shifts the mean by 0.1 standard deviations, `scale` widens
the spread, `ramp` shifts gradually over 50 windows, `bimodal` changes shape while keeping mean
and variance.

<!-- results:drift -->
Window of 200 rows:

| Scenario | psi | ks | wasserstein | mean_shift | cusum | ewma |
|---|---|---|---|---|---|---|
| false alarm (held out) | 5.1% | 5.0% | 4.8% | 4.5% | 4.9% | 6.0% |
| mean:0.05 | 6.9% / 36 | 14.6% / 40 | 20.5% / 42 | 20.8% / 38 | 90.3% / 23 | 79.7% / 26 |
| mean:0.1 | 19.4% / 45 | 55.4% / 33 | 76.5% / 25 | 76.8% / 24 | 100.0% / 8 | 100.0% / 7 |
| mean:0.25 | 99.9% / 6 | 100.0% / 2 | 100.0% / 1 | 100.0% / 1 | 100.0% / 3 | 100.0% / 2 |
| scale:1.1 | 25.4% / 35.5 | 10.8% / 36 | 24.9% / 39 | 13.7% / 41 | 7.8% / 45 | 9.8% / 38 |
| scale:1.25 | 100.0% / 6 | 71.5% / 27 | 100.0% / 3 | 37.5% / 36 | 17.6% / 42 | 21.4% / 38 |
| ramp:0.25 | 98.2% / 46 | 100.0% / 37 | 100.0% / 32 | 100.0% / 31 | 100.0% / 20 | 100.0% / 19 |
| bimodal:0.9 | 100.0% / 1 | 100.0% / 2 | 99.1% / 10 | 4.3% / 48.5 | 4.2% / 43 | 4.7% / 41.5 |

Window of 1,000 rows:

| Scenario | psi | ks | wasserstein | mean_shift | cusum | ewma |
|---|---|---|---|---|---|---|
| false alarm (held out) | 5.6% | 6.1% | 4.7% | 4.7% | 6.8% | 4.7% |
| mean:0.05 | 26.7% / 36 | 56.0% / 30 | 71.8% / 24 | 73.2% / 23.5 | 99.9% / 19 | 99.0% / 10 |
| mean:0.1 | 96.7% / 11 | 99.9% / 4 | 100.0% / 2 | 100.0% / 2 | 100.0% / 8 | 100.0% / 3 |
| mean:0.25 | 100.0% / 1 | 100.0% / 1 | 100.0% / 1 | 100.0% / 1 | 100.0% / 3 | 100.0% / 1 |
| scale:1.1 | 99.3% / 6 | 44.4% / 34 | 98.5% / 10 | 8.3% / 39 | 4.6% / 49 | 5.1% / 41 |
| scale:1.25 | 100.0% / 1 | 100.0% / 1 | 100.0% / 1 | 31.5% / 36 | 6.6% / 40 | 11.4% / 31 |
| ramp:0.25 | 100.0% / 24 | 100.0% / 20 | 100.0% / 17 | 100.0% / 17 | 100.0% / 19 | 100.0% / 13.5 |
| bimodal:0.9 | 100.0% / 1 | 100.0% / 1 | 100.0% / 1 | 4.2% / 45.5 | 4.9% / 43 | 3.3% / 31 |

Cells are detection probability within 80 windows of the change / median windows to detect. 1,000 streams per cell, reference of 10,000 rows, Monte Carlo standard error at most 1.6%.
<!-- /results:drift -->

No detector wins everywhere. CUSUM and EWMA are the most reliable on the smallest mean shifts,
are slower than a single-window test once a shift is large relative to window noise, barely see
changes of spread and do not see the shape change. PSI is weak on small mean shifts and strong on
spread and shape.

**The usual PSI cut-offs depend on window size.** The same number is noise at one size and
insensitive at another:

<!-- results:psi_rule -->
| Window rows | PSI threshold | Any false alarm in 100 stable windows | Windows flagged after a 0.25 sd mean shift |
|---|---|---|---|
| 50 | 0.1 | 100.0% | 94.5% |
| 50 | 0.25 | 100.0% | 50.2% |
| 100 | 0.1 | 100.0% | 79.1% |
| 100 | 0.25 | 60.0% | 11.4% |
| 200 | 0.1 | 94.1% | 53.3% |
| 200 | 0.25 | 0.0% | 0.5% |
| 1,000 | 0.1 | 0.0% | 4.8% |
| 1,000 | 0.25 | 0.0% | 0.0% |
<!-- /results:psi_rule -->

**Input drift detectors cannot see concept drift.** Here the inputs never change and the
relation to the label does; monitoring loss needs labels but is the one that notices.

<!-- results:concept -->
| True weight on x0 | Detected by PSI on x0 | Detected by CUSUM on loss | Median windows, loss CUSUM |
|---|---|---|---|
| 1.2 to 0.9 | 3.7% | 100.0% | 9 |
| 1.2 to 0.6 | 3.7% | 100.0% | 3 |
<!-- /results:concept -->

**Calibrating thresholds from one reference sample** (`modelgate.drift.calibrate`). The first
version ignored the reference's own noise and these measurements showed it:

<!-- results:calibrate_fn -->
| Detector | Fixed reference (first version) | Resampled reference (current) |
|---|---|---|
| psi | 14.0% ± 3.5% | 8.0% ± 2.7% |
| ks | 8.0% ± 2.7% | 4.0% ± 2.0% |
| wasserstein | 5.0% ± 2.2% | 3.0% ± 1.7% |
| mean_shift | 3.0% ± 1.7% | 2.0% ± 1.4% |
| cusum | 30.0% ± 4.6% | 10.0% ± 3.0% |
| ewma | 21.0% ± 4.1% | 7.0% ± 2.5% |

100 independent references per cell; target 5%.
<!-- /results:calibrate_fn -->

Resampling the reference brings the rates much closer to the target, though CUSUM still alarms
about twice as often as asked. Treat a calibrated threshold as approximate, and check a chart's alarm rate on your
own stable history.

## On a real stream
The simulations assume independent rows from a fixed distribution. The public
[Electricity](https://www.openml.org/d/151) stream (45,312 half-hours of the New South Wales
market, 1996 to 1998) has neither: the label matches the previous row's 85% of the time. A
logistic model is retrained every week, gated against a champion trained four weeks earlier on
the next four weeks of labels, and then checked on the four weeks after that. The same replay on
shuffled rows is the control.

**Did the gates' decisions hold up?**

<!-- results:real_gates -->
| Row order | Rule | Passed | Passed, then regressed | Blocked, then fine |
|---|---|---|---|---|
| real | point estimate (old rule) | 64 of 115 | 17.2% | 54.9% |
| real | interval, log loss | 63 of 115 | 14.3% | 51.9% |
| real | interval, log loss, whole days | 45 of 115 | 15.6% | 61.4% |
| real | full gate | 31 of 115 | 16.1% | 65.5% |
| shuffled | point estimate (old rule) | 462 of 575 | 3.9% | 89.4% |
| shuffled | interval, log loss | 367 of 575 | 2.7% | 90.4% |
| shuffled | interval, log loss, whole days | 367 of 575 | 3.0% | 90.9% |
| shuffled | full gate | 58 of 575 | 0.0% | 94.2% |

"Regressed" means the candidate's log loss over the following four weeks was worse than the champion's by more than 0.005. Across all replays, whatever the gate said, that happened in 29.6% (real order) and 5.2% (shuffled).
<!-- /results:real_gates -->

In time order, a candidate that passed still went on to regress about one time in six or seven,
whichever rule passed it. That is less often than across all replays, but far more often than on
shuffled rows. The rules cannot be ranked from this: each rate rests on a few dozen passes, and
weekly replays overlap.

**Why the intervals fall short.**

<!-- results:real_intervals -->
| Row order | Whole-day / per-row standard error (median) | Next weeks above per-row upper bound | Above whole-day upper bound |
|---|---|---|---|
| real | 3.43 | 40.9% | 23.5% |
| shuffled | 0.99 | 10.4% | 11.3% |
<!-- /results:real_intervals -->

Treating whole days as the independent unit gives a standard error several times the per-row
one, and on shuffled rows the two agree, so the per-row interval is much too narrow on this
stream. Both estimates are noisy, so even exchangeable data would put the next weeks above the
bound about 8% of the time, not 2.5%. In time order they stay above it far more often than that
even with whole-day errors: days are not independent either, or the process changes, and this
study does not separate the two.

**Widening the intervals.** `--block-rows` (rows must be in time order) swaps the per-row
variance for a circular block bootstrap in every paired check. The candidates, the rule for
choosing among them and the bar for calling the problem fixed were
[written down first](docs/INTERVALS_PLAN.md). On synthetic data with correlated rows, per-row
coverage of a 97.5% bound falls to 80.6% and one-week blocks (336 rows) hold 98.8%. On this
stream one-week blocks cut the next-window misses from 40.9% to 12.2% and the share of passes
that regressed from 14.3% to 7.4%, with intervals about five times wider and 27 passes instead
of 63. The bar was at most 12% and at most 5%, so **it is not fixed**
([full tables](docs/RESEARCH.md#intervals-for-dependent-rows)). The default is unchanged.

**Drift detectors on the same stream.** A model and the thresholds are fitted on the first
eight weeks and then left alone.

<!-- results:real_drift -->
| Signal | Detector | First alarm (week) | Weeks over threshold, real order | Shuffled streams with any alarm |
|---|---|---|---|---|
| score | psi | 1 | 100.0% | 10.0% |
| score | ks | 2 | 99.2% | 5.0% |
| score | wasserstein | 2 | 92.1% | 2.5% |
| score | mean_shift | 4 | 74.6% | 5.0% |
| score | cusum | 5 | 96.8% | 12.5% |
| score | ewma | 4 | 94.4% | 10.0% |
| nswdemand | psi | 1 | 91.3% | 5.0% |
| nswdemand | ks | 1 | 88.9% | 10.0% |
| nswdemand | wasserstein | 1 | 77.0% | 5.0% |
| nswdemand | mean_shift | 1 | 73.8% | 5.0% |
| nswdemand | cusum | 3 | 97.6% | 12.5% |
| nswdemand | ewma | 2 | 92.9% | 10.0% |

126 weekly windows; thresholds calibrated for a 5.0% chance of any alarm over all of them; 40 shuffled streams.
<!-- /results:real_drift -->

In time order every detector alarms within weeks and stays over threshold most of the time,
while on shuffled rows only 2.5% to 12.5% of streams raise any alarm (target 5%, noisy at 40
streams). The alarms correctly say that later weeks differ from
the first eight. They do not say when the model got worse, so on data like this an alarm alone
is not a reason to act.

## Reproduce
    ./reproduce.sh               # environment, tests, then every committed result (tens of minutes)
    ./reproduce.sh sequential    # or one of: gate, sequential, drift, real_data, interval, demo

`python -m studies.figure` redraws the figure.
Seeds and sizes are in [studies/configs](studies/configs), per-trial outcomes in `results/raw/`,
and the versions used in `requirements-lock.txt`. The
real-data study downloads the Electricity file (about 3 MB, listed by OpenML as "Public") into
`data/`, checks its hash and never commits it. To regenerate the committed files instead of
comparing against them, run `python -m studies.gate_study` (likewise `sequential_study` and
`drift_study --workers 6`) and then `python -m studies.report`.

CI checks types and style, runs the tests on Python 3.11 and 3.12, checks that these tables
follow from `results/*.json` and those from the raw files, and smoke-tests the server. It runs
the studies only in `--quick` mode; the full comparison is the manual `reproduce` workflow.

## Carry the research on
[docs/RESEARCH.md](docs/RESEARCH.md) has the results of five follow-up experiments (small
reference samples, chart settings, earlier looks, mixture tuning, a tighter margin), the open
questions, and where to plug in a new detector, decision rule or sequential bound. The
experiments are committed with their raw trials; `./reproduce.sh` does not re-run them.

## Limits
- One real dataset, old and normalised; everything else is synthetic. Delayed and biased labels
  are not studied.
- By default the gates assume independent rows. Where rows move together their intervals are too
  narrow, as the real stream shows. `--block-rows` widens them for dependence between neighbouring
  rows; it does not cover a process that changes after the holdout.
- Testing many candidates on one holdout inflates false passes. Nothing here corrects for that.
- The online guard assumes labels do not depend on which model served.
- The sequential guarantee is asymptotic.
- Slice checks only look for harm in the slices you name, and small slices are skipped.
- Only standardised logistic regression artifacts; only binary classification.
- One host, one SQLite file; not load tested. Operator auth is a single shared token.
- Drift detectors are a library; the service does not schedule them.
