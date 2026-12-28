"""Re-run every committed study and the demo, and compare with the committed results.

    python -m studies.reproduce                 everything (tens of minutes)
    python -m studies.reproduce sequential      one of: gate, sequential, drift, real_data, interval, demo

Numbers should match exactly on the platform recorded in each results file. Elsewhere,
floating-point differences can move a borderline trial; differences are listed, not hidden.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from studies import electricity
from studies.common import RESULTS, ROOT

STUDIES = ("gate", "sequential", "drift", "real_data", "interval", "demo")


def differences(a, b, path="", tolerance=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            yield from differences(a.get(key), b.get(key), f"{path}.{key}", tolerance)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            yield from differences(x, y, f"{path}[{i}]", tolerance)
    elif isinstance(a, float) and isinstance(b, float):
        if abs(a - b) > tolerance * max(1.0, abs(a)):
            yield f"{path}: committed {a}, got {b}"
    elif a != b:
        yield f"{path}: committed {a!r}, got {b!r}"


def main():
    chosen = sys.argv[1:] or list(STUDIES)
    if unknown := set(chosen) - set(STUDIES):
        sys.exit(f"unknown study {sorted(unknown)}; choose from {STUDIES}")
    # one BLAS thread: the studies parallelise over streams, and it removes a source of variation
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        for study in chosen:
            if study == "demo":
                name, command = "release_cycle", ["modelgate.demo", "--out", f"{tmp}/release_cycle.json"]
            else:
                if study in ("real_data", "interval"):
                    electricity.fetch()  # public dataset, about 3 MB, checked against its hash
                name, command = f"{study}_study", [f"studies.{study}_study", "--out", tmp]
            subprocess.run([sys.executable, "-m", *command], check=True, cwd=ROOT, env=env,
                           stdout=subprocess.DEVNULL)
            committed = json.loads((RESULTS / f"{name}.json").read_text())
            got = json.loads((Path(tmp) / f"{name}.json").read_text())
            if isinstance(got, dict):
                committed.pop("environment", None)
                got.pop("environment", None)
            found = list(differences(committed, got))
            failed |= bool(found)
            print(f"{name}: {'reproduced' if not found else f'{len(found)} differences'}")
            print("\n".join(found[:20]), end="\n" if found else "")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
