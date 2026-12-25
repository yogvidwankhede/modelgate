#!/bin/sh
# One command: build the environment, run the tests, and re-run every committed result.
# Arguments are passed to studies.reproduce, e.g. ./reproduce.sh sequential
set -eu
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
    "${PYTHON:-python3}" -m venv .venv
    .venv/bin/python -m pip install --quiet -r requirements-lock.txt
    .venv/bin/python -m pip install --quiet --no-deps -e .
fi
.venv/bin/python -m pytest -q
.venv/bin/python -m studies.report --check
.venv/bin/python -m studies.figure --check
.venv/bin/python -m studies.reproduce "$@"
