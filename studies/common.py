"""Configs, results and command line shared by the studies.

Each study is two steps: `run(config, workers)` produces raw per-trial arrays, and
`summarise(config, raw)` turns them into the committed JSON. Keeping them apart means a saved run
can be re-analysed without repeating it, and a test checks that the JSON follows from the raw data.
"""

import argparse
import json
import platform
import tomllib
from pathlib import Path

import numpy as np
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = Path(__file__).resolve().parent / "configs"
RESULTS = ROOT / "results"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def mc_se(rate, trials):
    """Monte Carlo standard error of an estimated proportion."""
    return float(np.sqrt(rate * (1 - rate) / trials))


def merge(base, override):
    out = dict(base)
    for key, value in override.items():
        out[key] = merge(out[key], value) if isinstance(value, dict) and key in out else value
    return out


def _read(path):
    """A TOML config; `extends = "<relative path>"` starts from another one."""
    config = tomllib.loads(Path(path).read_text())
    base = config.pop("extends", None)
    return merge(_read(Path(path).parent / base), config) if base else config


def load_config(path, quick=False):
    config = _read(path)
    overrides = config.pop("quick", {})
    return merge(config, overrides) if quick else config


def write(config, summary, raw, out):
    out = Path(out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    name = config["name"]
    payload = {
        "data": "synthetic",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                        "machine": f"{platform.system()} {platform.machine()}"},
        "config": config,
        **summary,
    }
    (out / f"{name}.json").write_text(json.dumps(payload, indent=1) + "\n")
    np.savez_compressed(out / "raw" / f"{name}.npz", **raw)
    print(f"wrote {out / name}.json and raw/{name}.npz")


def load_raw(name, directory=RESULTS):
    with np.load(Path(directory) / "raw" / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def main(default_config, run, summarise, description):
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=CONFIGS / default_config)
    p.add_argument("--out", type=Path, help="output directory (default: results/)")
    p.add_argument("--quick", action="store_true", help="tiny run; writes nothing unless --out is given")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resummarise", action="store_true",
                   help="rebuild the JSON from saved raw results, with this config's analysis settings")
    p.add_argument("--raw-from", type=Path, default=RESULTS, help="where --resummarise reads raw results")
    a = p.parse_args()
    config = load_config(a.config, a.quick)
    out = a.out or (None if a.quick else RESULTS)
    raw = load_raw(config["name"], a.raw_from) if a.resummarise else run(config, a.workers)
    summary = summarise(config, raw)
    if out is None:
        print(json.dumps(summary, indent=1)[:2000])
    else:
        write(config, summary, raw, out)
