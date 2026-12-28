# Plan: intervals for rows that are not independent

Written and committed before any of the new intervals were computed, so the method cannot be
picked to flatter the real-data result. Deviations are listed at the end, with reasons.

## What is already known
The real-data study has been run. On Electricity, in time order, the next four weeks' mean
log-loss difference exceeded the per-row upper bound in 40.9% of replays (10.4% shuffled), and a
standard error over whole days lowered that only to 23.5%. So this is not a blind test on that
stream: the per-row and whole-day results were seen before this plan was written.

## Two different questions
1. **Coverage.** Does the upper bound exceed the true mean difference at the stated rate (97.5%)?
   This needs a known truth, so it can only be asked of synthetic data.
2. **The next window.** Does the next window's observed mean stay below the bound? A confidence
   bound does not promise this. With exchangeable rows and equal windows a 97.5% bound is exceeded
   about 8% of the time (1.96 / sqrt(2) standard errors), and a change over time adds to that.

## Candidates
All replace the per-row variance of each row's influence value with a long-run variance in time
order. Log loss and slices use the paired per-row difference; AUC uses DeLong's influence values.

| Name | Variance | Quantile |
|---|---|---|
| per-row | rows independent (current gate) | normal |
| block-24, -48, -96, -336 | circular block bootstrap, blocks of that many rows, computed exactly | t, blocks - 1 degrees of freedom |
| auto | the same, block length by Politis and White (2004, corrected by Patton et al. 2009) | t, rows / block - 1 degrees of freedom |

## Selection, on synthetic data only
Stationary stream whose marginal distribution matches the independent case, so the true
difference is computed once from a large independent sample. Features follow an AR(1) with
coefficient rho, and labels depend also on a latent AR(1) term with the same rho.
rho in {0, 0.5, 0.9, 0.97}; 1,344 rows per holdout (28 days of 48); 4,000 holdouts per rho.

Rule, fixed now: among methods whose log-loss coverage at rho = 0 is at least 96%, choose the one
whose lowest coverage over rho in {0.5, 0.9, 0.97} is highest. Methods within one Monte Carlo
standard error of that are tied, and the tie goes to the smaller median half-width. A second set
with rho = 0.995 (wandering slower than the holdout is long) is reported but not used to choose.

## Confirmation, on Electricity, once
Same replays as the committed study. Primary method: the one chosen above, applied to the log-loss
bound. For every candidate, in time order and on shuffled rows, report:
- next-window mean above the upper bound (nominal for exchangeable rows: about 8%);
- passed, then regressed, and how many replays pass;
- median half-width relative to per-row.

Also reported, as secondary: the chosen method with its half-width multiplied by sqrt(2), a
prediction bound for a next window of equal length (nominal 2.5% when stationary).

**The problem counts as fixed only if**, in time order, the primary method's next-window miss rate
is at most 12% and candidates it passes regress in at most 5% of cases. Otherwise the write-up says
it is not fixed. Replays overlap, so these rates get no confidence intervals.

## What changes in the code
`GatePolicy` gets an optional block length; the default stays per-row, so earlier committed
results do not change. No new data is downloaded.

## Deviations
None. The results are in docs/RESEARCH.md.
