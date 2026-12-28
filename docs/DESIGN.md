# Design

## Problem
A team replaces a binary classifier in production. Four things go wrong in practice: the new
model is no better and the holdout was too small to show it; it is better on average and much
worse for one group; it passes offline and fails on live inputs; and nobody can say afterwards
who changed what. modelgate is a small system that addresses each, small enough to read in one
sitting.

## Goals
- Promotion decisions that account for sampling error.
- Staged rollout whose stop rule stays valid under continuous monitoring.
- One consistent production pointer under concurrent operators and processes.
- A record of every decision, with the data and policy that produced it.
- Error rates of the statistical parts measured, not assumed.

## Non-goals
Training, feature storage, multi-host serving, user management, models other than standardised
logistic regression, and tasks other than binary classification.

## Components

    CLI / HTTP ──> rollout.Router ──> registry.Registry ──> SQLite (WAL) + blobs/<sha256>
                        │                    │
                        │                    └── gates.evaluate ── stats (DeLong, intervals)
                        └── stats.confidence_sequence
    drift.* is a library over arrays; the service does not call it.

## Data model
| Table | Holds | Invariant |
|---|---|---|
| `versions` | id and artifact digest | a digest has one version; rows never change |
| `history` | promote and rollback events | production is the top of the stack they replay to |
| `rollouts` | champion, challenger, fraction, running statistics | at most one `active` (unique index) |
| `predictions` | both scores, what was served, label | keyed by request id, so retries are idempotent |
| `audit` | who, what, payload, previous hash, hash | append-only by trigger; hash chained |

Artifacts, and the evaluation set behind each gate decision, are files named by their SHA-256,
written to a temporary file, synced and renamed, and re-hashed on every read.

## Offline gates
Both models score the same rows, so every comparison is paired.

- **AUC**: DeLong's covariance of the two AUCs gives the standard error of their difference.
- **Log loss**: normal interval on the mean per-row difference, probabilities clipped to
  [1e-4, 1 - 1e-4].
- **Calibration**: difference in 10-bin equal-mass ECE with a paired bootstrap standard error.
  The percentile bootstrap was tried and dropped: resampling inflates ECE within bins, so its
  quantiles can exclude the estimate itself.
- **Slices**: log loss per group.

Each check is a non-inferiority test at one-sided level `alpha`: pass if the upper bound of the
degradation is within the margin, fail if the lower bound exceeds it, otherwise inconclusive.
Inconclusive blocks. Requiring all aggregate checks to pass is an intersection-union test, so
they need no multiplicity correction.

Slices are treated differently on purpose. Proving non-inferiority in every small group would
block nearly every candidate, so a slice blocks only on evidence that its harm exceeds the slice
margin, with Holm's correction across slices. A passing slice therefore means "no harm
detected". Its upper bound, recorded in the audit log, says how much could be hiding.

The first model has no champion and only has to show AUC above a floor.

## Online guard
During a rollout both models score every request; the challenger is served to a deterministic,
monotone hash split of units. When a label arrives, the paired log-loss difference updates a
running mean and variance. The guard evaluates a normal-mixture confidence sequence after each
label: abort if the lower bound exceeds the margin; allow promotion only if the upper bound is
within it. A fixed-sample interval checked this often has a much higher error rate than its
nominal level (see the study in the README). With an estimated variance the guarantee is
asymptotic, hence `min_labels`.

The pairing assumes labels do not depend on which model served. Where predictions change
outcomes (ranking, fraud blocking) compare the served arms instead; that is not implemented.

## Where the intervals do not hold
By default every gate assumes independent rows. On the one real time series tried, the per-row
standard error is several times too small (README, "On a real stream").

`GatePolicy.block_rows` (CLI `--block-rows`) replaces it for holdouts whose rows are in time
order: log loss, slices and AUC (through DeLong's influence values) use the variance of the
circular block bootstrap, computed exactly, with a Student t quantile; the ECE bootstrap
resamples whole blocks. "auto" picks the length by Politis and White. It handles dependence
between neighbouring rows, not a process that changes after the holdout, and on the real stream
it did not reach the target set for it ([study](RESEARCH.md#intervals-for-dependent-rows)). The
online guard is unchanged and still assumes independent labels.

## Concurrency
State changes run inside `BEGIN IMMEDIATE`, which SQLite serialises across threads and
processes. Gates take seconds, so they run outside the lock, and the result is applied only if
the champion is unchanged; otherwise the caller gets `Conflict`. Rollback takes the version the
operator believes is live, so two responders cannot roll back twice. Readers use WAL and are not
blocked by writers. SQLite locking is unreliable on network file systems, which limits this to
one host.

## Failure modes
| Failure | Behaviour |
|---|---|
| Challenger raises while scoring | champion's answer is served; after `max_errors` the rollout aborts |
| Champion artifact damaged | `/healthz` and first load fail; rollback refuses a damaged target |
| Crash mid-write | SQLite transaction rolls back; blobs are renamed into place or absent |
| Labels never arrive | rollout stays undecided; nothing is promoted by timeout |
| Rollback during a rollout | rollout aborted in the same transaction |

## Security
Artifacts are JSON, so loading one cannot run code (the earlier version used pickle).
Operator routes need a bearer token and are disabled when none is set. The token identifies
"an operator", not a person. `/predict`, `/feedback` and `/status` are unauthenticated, and whoever can
call the first two can invent traffic and labels that abort a rollout or make a challenger look
promotable (promoting it still needs the token). Put them behind a gateway. Anyone who can write the registry directory controls the system; the
hash chain detects careless edits, and only an externally stored head detects a rebuilt log.

## Alternatives considered
| Alternative | Why not |
|---|---|
| Point-estimate thresholds | passes harmful candidates often; measured in the README |
| Superiority test (must be better) | blocks equal models that are cheaper or newer |
| Bootstrap for every metric | slower; DeLong and the CLT suffice for AUC and log loss |
| SPRT | needs a specified alternative; a confidence sequence gives an interval operators can read |
| pickle or joblib artifacts | code execution on load |
| Postgres | would allow several hosts; not needed to demonstrate the semantics |
| Automatic rollback on input drift | moved inputs do not show an older model would do better |
