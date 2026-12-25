# modelgate

A small model registry: content-addressed artifacts, promotion gates on AUC and log loss,
rollback with history, integrity checks on load, and drift detection (population stability index).

    pip install -r requirements.txt
    python -m modelgate.demo

The demo runs one release cycle on synthetic data: two promotions, one model blocked
(AUC 0.60 against 0.82 in production), input drift rising from stable to major, a retraining
request, and an operator rollback. Its log is in [results/release_cycle.json](results/release_cycle.json).

## Design choices
Drift asks for retraining rather than rolling back, because moved inputs do not show that an
older model would do better.

## Limits
Single process, SQLite, synthetic data, one drift statistic. No serving layer or deployment.
