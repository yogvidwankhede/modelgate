# Research guide

What is open in this project, what to try next, and how to run it. These are questions about how
established methods behave in this system, not claims of new methods. None of the experiments
under "Ready to run" has been run; no result for them is implied.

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

## Ready to run
| Experiment | Command (add `--out var/exp`) | What would answer the question |
|---|---|---|
| Small reference | `python -m studies.drift_study --config studies/configs/experiments/small_reference.toml` | held-out false alarm and `calibrate` rates against the 5% target |
| Chart parameters | `python -m studies.drift_study --config studies/configs/experiments/chart_parameters.toml` | delay at `mean:0.05` against `mean:0.25` per setting |
| Early looks | `python -m studies.sequential_study --config studies/configs/experiments/early_looks.toml` | error rates at the margin against 2.5% |
| Mixture tuning | `python -m studies.sequential_study --config studies/configs/experiments/mixture_tuning.toml` | median labels to decide against `n_opt = 2000` |
| Tight margin | `python -m studies.gate_study --config studies/configs/experiments/tight_margin.toml --resummarise` | pass rates at each true rise |

In the tight-margin run, the old rule's thresholds are unchanged except the log-loss margin.

## Open questions

### 1. What happens when rows are not independent?
Every interval assumes independent rows. On the Electricity stream the
whole-day standard error of the log-loss difference is several times the per-row one (README,
"On a real stream"). With repeated users the standard errors are too small
and false passes should rise. *Experiment:* in `gate_study.population`, give rows a cluster id
with a shared noise term and sample whole clusters; measure the pass rate at the margin as the
intra-cluster correlation grows. Then add a cluster bootstrap or cluster-robust variance as a
second rule and compare. *Needs code.*

### 2. How fast does reusing a holdout inflate false passes?
Try `k` candidates that are each exactly at the margin on one holdout and count how often any
passes. Compare Bonferroni, a fresh split per candidate and e-value based corrections.
*Needs code:* the saved trials draw a new holdout per candidate set, so they cannot answer this.

### 3. When is the confidence sequence trustworthy, and can it be tighter?
Its guarantee is asymptotic. Early looks and mixture tuning above are config changes. Beyond
that, add a betting-based or empirical-Bernstein sequence (Waudby-Smith and Ramdas) to `BOUNDS`;
those give finite-sample guarantees for bounded differences, which the probability clip provides.
Also try heavier tails by widening the clip `modelgate.stats.EPS`.

### 4. How good are thresholds calibrated from a small or autocorrelated reference?
With 10,000 reference rows the nested bootstrap still leaves CUSUM above target (see README).
Run the small-reference experiment. Then add autocorrelated streams and compare the current
bootstrap with a block bootstrap. *Second part needs code.*

### 5. Is there a detector setting that is good at both small and large shifts?
Run the chart-parameters experiment, then try a combined rule (alarm if either a Shewhart or a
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
`studies/real_data_study.py` finds that intervals which behave on shuffled rows are exceeded far
more often in time order. To split the causes: vary the block length from a day to several weeks;
shuffle whole weeks instead of rows; vary `holdout_rows` and `champion_lag` (config changes, use
`--out var/exp`). For drift, refresh the reference on a schedule and measure whether alarms then
line up with rises in loss. *Block length, week shuffles and reference refresh need code.* A
second dataset with a time order would show whether any of this is particular to electricity
prices.
