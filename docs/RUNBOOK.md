# Runbook

`modelgate` commands take `--root DIR` (default `var/registry`) and `--actor NAME`, and print
JSON. Exit code 0 is success, 2 means a gate said no, 1 is any other error.

## Try it on synthetic files
    modelgate example var/example
    modelgate register var/example/champion.json
    modelgate promote 1 --eval var/example/holdout.npz
    modelgate register var/example/challenger.json
    modelgate shadow 2 --eval var/example/holdout.npz
    modelgate canary 0.1
    modelgate status

## Start the service
    export MODELGATE_TOKEN="$(openssl rand -hex 32)"
    modelgate --root var/registry serve --host 127.0.0.1 --port 8000

    curl -s localhost:8000/predict -H 'content-type: application/json' \
      -d '{"request_id": "r1", "features": {"x0": 0.4, "x1": -1.0, "x2": 0.2, "x3": 0, "x0_if_b": 0}}'
    curl -s localhost:8000/feedback -H 'content-type: application/json' \
      -d '{"request_id": "r1", "label": 1}'

Terminate TLS and rate-limit in a proxy. `GET /healthz` is 200 only when a champion exists and
its artifact verifies.

## Release a model
1. Export the model as `modelgate.linear/v1` JSON (`LinearModel.to_bytes`) and the holdout as
   `.npz` (`EvalSet.to_bytes`). The holdout must not have been used in training.
2. `modelgate register model.json`
3. `modelgate check VERSION --eval holdout.npz` (changes nothing). If the holdout is in time
   order and neighbouring rows are alike, add `--block-rows N` (one natural cycle of rows, such
   as a week) to this and the next step
4. `modelgate shadow VERSION --eval holdout.npz`
5. Watch `modelgate status`. When errors stay at 0: `modelgate canary 0.05`, then raise it.
6. When `promotable` is true: `modelgate advance`.

The first model ever uses `modelgate promote VERSION --eval holdout.npz` instead of 4 to 6.
`promote` also skips the online stage for later models; reserve it for when no live labels will
ever exist. It is refused while a rollout is active.

After each release, store the output of `modelgate verify-audit` somewhere the service cannot
write.

## Stop a rollout
    modelgate abort "reason"

## Roll back
    modelgate status
    modelgate rollback "what happened" --expected CURRENT_VERSION

## When something is wrong
| Symptom | Likely cause | Action |
|---|---|---|
| Promotion blocked, `inconclusive` | holdout too small for the margin | get more labelled rows; do not widen the margin to get through |
| Promotion blocked, one `slice` fails | harm concentrated in a group | inspect that group's data and features |
| `Conflict: production changed` | another operator acted | re-run `status`, then decide again |
| `rollout aborted: log loss` | live performance worse than offline | check the feature pipeline for train/serve skew |
| `rollout aborted: challenger errors` | missing or non-finite features | compare the challenger's feature list with the caller |
| Never `promotable` | few labels, or a difference near the margin | wait for labels or abort |
| `/healthz` 500, digest mismatch | damaged blob | restore `blobs/<digest>` from backup, or roll back |
| `verify-audit` fails | log edited or restored | treat as a security incident; keep a copy of the database |
| `database is locked` after 30 s | a stuck writer, or a network file system | find the process; keep the registry on local disk |
| Drift alarm | inputs moved | check the pipeline first, then label recent data and retrain; drift alone is not a reason to roll back |

## Drift monitoring
The service does not run detectors. Schedule a job that reads recent features or scores, uses a
threshold from `modelgate.drift.calibrate` for the window size you actually use, and runs a loss
CUSUM once labels arrive. Input detectors cannot see a change in the input-to-label relation.

## Backup
    sqlite3 var/registry/registry.db ".backup backup/registry.db"
    cp -R var/registry/blobs backup/blobs

Back up the database first: blobs are only added, so a later copy holds everything it refers to.

## Capacity
`predictions` grows by one row per request and is never pruned. Archive rows of finished
rollouts if size matters. Every prediction is a synced write, so throughput is bounded by disk;
it has not been load tested.
