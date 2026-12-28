# Research guide

What is open in this project, what to try next, and how to run it. These are questions about how
established methods behave in this system, not claims of new methods. The five experiment configs
have been run once each, on synthetic data; the results are below.

## How the experiments are built
- One TOML file per study in `studies/configs/`; every seed is in it. An experiment file
  `extends` a base config and states only what differs.
- Each study runs in two steps: `run(config, workers)` saves per-trial outcomes to
  `results/raw/*.npz`; `summarise(config, raw)` turns them into JSON. Change an analysis and use
  `--resummarise` without sampling again.
- Each results file records its config and library versions.
- `./reproduce.sh` re-runs everything committed and lists any number that differs.

```bash
python -m studies.drift_study --config studies/configs/experiments/small_reference.toml --out var/exp
```
`--quick` checks that an experiment runs (tiny sample, writes nothing). Full runs of the drift
and gate studies take tens of minutes.

## Extension points
| To add | Do this | Picked up by |
|---|---|---|
| A drift detector | class with `update(window) -> score`, add to `modelgate.drift.DETECTORS` | drift study, `calibrate` |
| A detector setting | `[variants]` entry in a config | drift study |
| A kind of drift | function in `studies.drift_study.SCENARIOS` | any `"kind:size"` in a config |
| A promotion rule | function in `studies.gate_study.RULES` (add new statistics in `run` if needed) | gate study |
| A gate check | return another `Check` in `modelgate.gates.evaluate` | gates, audit log |
| A sequential bound | function in `studies.sequential_study.BOUNDS`, name it in `bounds` | sequential study |
| Your own data | build an `EvalSet` and `LinearModel`, save with `to_bytes()` | CLI and gates |

A new detector or rule also needs a column in `studies/report.py` if it should appear in the
README; the report reads only the committed studies in `results/`.

## Experiments run
Raw trials and summaries are in `results/experiments/<name>/`. To repeat one, run its config
with `--out var/exp`:

```bash
python -m studies.drift_study --config studies/configs/experiments/small_reference.toml --out var/exp
python -m studies.drift_study --config studies/configs/experiments/chart_parameters.toml --out var/exp
python -m studies.sequential_study --config studies/configs/experiments/early_looks.toml --out var/exp
python -m studies.sequential_study --config studies/configs/experiments/mixture_tuning.toml --out var/exp
python -m studies.gate_study --config studies/configs/experiments/tight_margin.toml --resummarise --out var/exp
```

### A small reference sample (question 4)
<!-- results:exp_reference -->
| Reference rows | Measured | psi | ks | wasserstein | mean_shift | cusum | ewma |
|---|---|---|---|---|---|---|---|
| 10,000 | false alarm (held out) | 5.1% | 5.0% | 4.8% | 4.5% | 4.9% | 6.0% |
| 10,000 | detects mean:0.1 | 19.4% | 55.4% | 76.5% | 76.8% | 100.0% | 100.0% |
| 10,000 | calibrate, fixed reference | 14.0% | 8.0% | 5.0% | 3.0% | 30.0% | 21.0% |
| 10,000 | calibrate, resampled | 8.0% | 4.0% | 3.0% | 2.0% | 10.0% | 7.0% |
| 1,000 | false alarm (held out) | 5.4% | 5.7% | 4.2% | 4.7% | 4.6% | 4.9% |
| 1,000 | detects mean:0.1 | 16.1% | 40.8% | 51.2% | 52.4% | 82.8% | 81.9% |
| 1,000 | calibrate, fixed reference | 73.0% | 43.0% | 25.0% | 22.0% | 67.0% | 64.0% |
| 1,000 | calibrate, resampled | 9.0% | 5.0% | 4.0% | 2.0% | 4.0% | 4.0% |

Window of 200 rows for the first two rows of each block and 500 for `calibrate` (100 references each); target false-alarm rate 5%.
<!-- /results:exp_reference -->

With 1,000 reference rows, thresholds calibrated on resampled references keep false alarms near
the target, and pay for it in detection: on 200-row windows every detector finds a 0.1 sd shift
less often than with 10,000 (CUSUM and EWMA fall from 100% to about 82%, the single-window mean
test from 77% to 52%). A threshold calibrated on the reference as if it were exact fails badly at
this size, so the resampling in `calibrate` matters much more here than in the base study.

### Chart settings (question 5)
<!-- results:exp_charts -->
| Window rows | Scenario | CUSUM 0.25 | CUSUM 0.5 | CUSUM 1.0 | EWMA 0.05 | EWMA 0.2 | EWMA 0.5 |
|---|---|---|---|---|---|---|---|
| 200 | false alarm | 3.8% | 4.9% | 4.5% | 4.8% | 6.0% | 5.1% |
| 200 | mean:0.05 | 94.7% / 33 | 90.3% / 23 | 66.9% / 28 | 92.1% / 28 | 79.7% / 26 | 49.3% / 34 |
| 200 | mean:0.1 | 100.0% / 14 | 100.0% / 8 | 100.0% / 7 | 100.0% / 11 | 100.0% / 7 | 99.8% / 10 |
| 200 | mean:0.25 | 100.0% / 5 | 100.0% / 3 | 100.0% / 2 | 100.0% / 4 | 100.0% / 2 | 100.0% / 2 |
| 1,000 | false alarm | 6.7% | 6.8% | 5.0% | 5.7% | 4.7% | 5.2% |
| 1,000 | mean:0.05 | 99.6% / 31 | 99.9% / 19 | 99.3% / 8 | 99.5% / 17 | 99.0% / 10 | 94.4% / 12 |
| 1,000 | mean:0.1 | 100.0% / 14 | 100.0% / 8 | 100.0% / 3 | 100.0% / 7 | 100.0% / 3 | 100.0% / 2 |
| 1,000 | mean:0.25 | 100.0% / 6 | 100.0% / 3 | 100.0% / 1 | 100.0% / 3 | 100.0% / 1 | 100.0% / 1 |

Detection probability / median windows to detect. The number after each chart is the CUSUM slack or EWMA weight; 0.5 and 0.2 are the defaults.
<!-- /results:exp_charts -->

No single setting is best. On 200-row windows a smaller slack or weight finds more of the 0.05 sd
shifts (CUSUM 0.25 and EWMA 0.05 against the defaults) and is slower on 0.25 sd shifts. On
1,000-row windows the larger CUSUM slack of 1.0 is the fastest CUSUM at every shift size shown.
Delays are medians over the streams that detected, so read them next to the detection rate. The
defaults are unchanged: the best choice depends on the window size and on the shift that matters.

### Looking early, and tuning the sequence earlier (question 3)
<!-- results:exp_sequential -->
| Confidence sequence, checked | True rise | Aborted | Promoted | Median labels to abort | Median labels to promote |
|---|---|---|---|---|---|
| from 500, every 100, to 20,000 (base) | +0.000 | 0.0% | 100.0% | - | 1,200 |
| from 500, every 100, to 20,000 (base) | +0.010 | 1.4% | 1.5% | 1,900 | 4,200 |
| from 500, every 100, to 20,000 (base) | +0.020 | 99.9% | 0.0% | 4,300 | 600 |
| from 500, every 100, to 20,000 (base) | +0.040 | 100.0% | 0.0% | 1,000 | - |
| from 30, every 10, to 2,000 | +0.000 | 0.0% | 83.7% | - | 1,000 |
| from 30, every 10, to 2,000 | +0.010 | 0.8% | 0.9% | 840 | 905 |
| from 30, every 10, to 2,000 | +0.020 | 20.8% | 0.1% | 1,300 | 630 |
| from 30, every 10, to 2,000 | +0.040 | 93.4% | 0.0% | 910 | - |
| base, mixture tuned at 500 | +0.000 | 0.0% | 100.0% | - | 1,200 |
| base, mixture tuned at 500 | +0.010 | 1.2% | 1.1% | 1,500 | 1,700 |
| base, mixture tuned at 500 | +0.020 | 99.9% | 0.0% | 4,900 | 600 |
| base, mixture tuned at 500 | +0.040 | 100.0% | 0.0% | 1,000 | - |

Margin 0.01; 4,000 streams per row.
<!-- /results:exp_sequential -->

Starting at 30 labels instead of 500, the confidence sequence still made wrong calls at the
margin under its 2.5% per side, so its asymptotics did not visibly break in this population
(bounded, light-tailed differences). The short horizon leaves many canaries undecided.
Tuning the mixture at 500 labels did not speed up promoting an equal model and made aborting a
candidate at twice the margin slower, so the default of 2,000 stays.

### A tighter margin
<!-- results:exp_margin -->
| True rise | Holdout rows | Interval gate, margin 0.005 | Interval gate, margin 0.002 | Old rule, log-loss margin 0.002 |
|---|---|---|---|---|
| +0.0000 | 1,000 | 23.8% | 5.3% | 66.6% |
| +0.0000 | 5,000 | 83.2% | 20.5% | 87.1% |
| +0.0000 | 20,000 | 100.0% | 65.8% | 99.3% |
| +0.0025 | 1,000 | 7.4% | 1.5% | 43.3% |
| +0.0025 | 5,000 | 23.5% | 0.8% | 37.8% |
| +0.0025 | 20,000 | 72.0% | 0.7% | 30.0% |
<!-- /results:exp_margin -->

A margin of 0.002 is expensive: even on 20,000 rows the interval gate turns away about a third
of equally good candidates. The old rule keeps passing candidates above the margin.

## Intervals for dependent rows
`studies/interval_study.py`, following [the plan](INTERVALS_PLAN.md) committed before it ran.
Data: synthetic for coverage, the real Electricity stream for confirmation.

<!-- results:interval_coverage -->
| Correlation (rho) | per_row | block_24 | block_48 | block_96 | block_336 | auto |
|---|---|---|---|---|---|---|
| 0 | 97.3% | 97.5% | 97.5% | 97.5% | 98.6% | 97.3% |
| 0.5 | 96.5% | 97.3% | 97.3% | 97.5% | 98.5% | 96.9% |
| 0.9 | 90.3% | 96.9% | 97.5% | 97.7% | 98.7% | 96.2% |
| 0.97 | 80.6% | 94.5% | 96.7% | 97.5% | 98.8% | 95.6% |
| 0.995 | 67.7% | 79.8% | 86.8% | 92.8% | 99.1% | 88.0% |
| width at 0, against per row | 1.00 | 1.01 | 1.02 | 1.04 | 1.29 | 1.00 |

Share of 4,000 holdouts whose log-loss upper bound was at or above the true difference; nominal 97.5%. Chosen by the plan's rule: block_336.
<!-- /results:interval_coverage -->

<!-- results:interval_real -->
| Row order | Method | Next weeks above bound | Passed | Passed, then regressed | Width against per row |
|---|---|---|---|---|---|
| real | per_row | 40.9% | 63 of 115 | 14.3% | 1.00 |
| real | block_24 | 28.7% | 49 of 115 | 16.3% | 2.80 |
| real | block_48 | 24.3% | 46 of 115 | 15.2% | 3.34 |
| real | block_96 | 20.0% | 36 of 115 | 11.1% | 4.00 |
| real | block_336 | 12.2% | 27 of 115 | 7.4% | 5.41 |
| real | auto | 23.5% | 42 of 115 | 14.3% | 3.51 |
| real | chosen_times_sqrt2 | 3.5% | 14 of 115 | 0.0% | 7.65 |
| shuffled | per_row | 10.4% | 367 of 575 | 2.7% | 1.00 |
| shuffled | block_24 | 10.8% | 365 of 575 | 2.7% | 1.01 |
| shuffled | block_48 | 11.5% | 360 of 575 | 3.3% | 1.02 |
| shuffled | block_96 | 10.6% | 344 of 575 | 3.5% | 1.05 |
| shuffled | block_336 | 6.6% | 267 of 575 | 2.6% | 1.32 |
| shuffled | auto | 10.6% | 365 of 575 | 2.5% | 1.00 |
| shuffled | chosen_times_sqrt2 | 2.4% | 139 of 575 | 0.0% | 1.86 |

Primary method block_336: 12.2% above the bound (target at most 12%) and 7.4% of passes regressed (target at most 5%), so by the plan's criteria the problem is not fixed.
<!-- /results:interval_real -->

What this shows, and what it does not:

- Per-row intervals are fine at rho = 0 and badly short at high correlation. A one-week block
  holds coverage on every stationary stream tried, at about 1.3 times the width when rows are in
  fact independent.
- The selection rule rewarded the highest worst-case coverage, so it picked a method that
  over-covers (above 98% where 97.5% was asked). A rule aiming closest to 97.5% would have picked
  shorter blocks, which did worse on the real stream. The rule was not changed afterwards.
- With 1,344 rows, a 336-row block leaves about three degrees of freedom. Much of the extra width
  is the t quantile paying for that.
- Scaling the bound by sqrt(2), a prediction bound for an equal-length next window, met both
  targets on the real stream (3.5% and 0.0%). It was declared secondary, passes only 14 of 115
  replays, and rests on one dataset, so it is a lead to test elsewhere and is not a gate option.
- A bound computed inside the holdout cannot see a change that happens afterwards.

## Open questions

### 1. What happens when rows are clustered?
Dependence in time is measured above. Repeated users are a different case: rows of one user move
together wherever they fall in the file. *Experiment:* in `gate_study.population`, give rows a
cluster id with a shared noise term and sample whole clusters; measure the pass rate at the
margin as the intra-cluster correlation grows, then add a cluster-robust variance. *Needs code.*

### 2. How fast does reusing a holdout inflate false passes?
Try `k` candidates that are each exactly at the margin on one holdout and count how often any
passes. Compare Bonferroni, a fresh split per candidate and e-value based corrections.
*Needs code:* the saved trials draw a new holdout per candidate set, so they cannot answer this.

### 3. When is the confidence sequence trustworthy, and can it be tighter?
Its guarantee is asymptotic. Early looks and mixture tuning above found no break. Next, add a betting-based or empirical-Bernstein sequence (Waudby-Smith and Ramdas) to `BOUNDS`;
those give finite-sample guarantees for bounded differences, which the probability clip provides.
Also try heavier tails by widening the clip `modelgate.stats.EPS`.

### 4. How good are thresholds calibrated from a small or autocorrelated reference?
With 10,000 reference rows the nested bootstrap still leaves CUSUM above target (see README).
The small-reference run above covers independent rows. Next, add autocorrelated streams and compare the current
bootstrap with a block bootstrap. *Second part needs code.*

### 5. Is there a detector setting that is good at both small and large shifts?
Given the chart-settings run above, try a combined rule (alarm if either a Shewhart or a
CUSUM threshold is crossed), recalibrated so the joint false-alarm rate is still 5%.

### 6. Slice harm: how small a problem in how small a group can be found?
Vary slice share, harm size and number of slices; compare Holm with Benjamini-Hochberg and with
a hierarchical model that shrinks slice estimates. Report detection power and false blocks.
*Needs code.*

### 7. Multivariate drift
All detectors look at one number. Compare per-feature tests with Bonferroni against MMD and a
classifier two-sample test on a change in correlation that leaves every marginal unchanged.
*Needs a multivariate scenario generator.*

### 8. Delayed and selective labels
The online guard sees labels immediately and for every request. Simulate delay, and missingness
that depends on the score, and measure how abort time and error rates move. *Needs code in the
sequential study.*

### 9. What separates dependence from change over time on real data?
One-week blocks remove most of the excess misses on Electricity, not all. To split what is left:
shuffle whole weeks instead of rows; vary `holdout_rows` and `champion_lag` (config changes, use
`--out var/exp`) so more blocks fit in a holdout; test the sqrt(2) prediction bound on a second
dataset with a time order. For drift, refresh the reference on a schedule and measure whether
alarms then line up with rises in loss. *Week shuffles and reference refresh need code.*
