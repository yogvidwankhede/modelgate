"""Shared helpers. All study data is synthetic and drawn from a known population."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy

RESULTS = Path(__file__).resolve().parents[1] / "results"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def args(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="tiny run that only checks the code works")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def save(name, payload, quick):
    payload = {"data": "synthetic", "numpy": np.__version__, "scipy": scipy.__version__,
               "python": platform.python_version(), **payload}
    text = json.dumps(payload, indent=1) + "\n"
    if quick:
        print(text[:2000])
        return
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(text)
    print(f"wrote results/{name}.json")


def mc_se(rate, trials):
    """Monte Carlo standard error of an estimated proportion."""
    return float(np.sqrt(rate * (1 - rate) / trials))
