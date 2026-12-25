"""The Electricity (Elec2) stream: half-hourly New South Wales market data, May 1996 to December 1998.

M. Harries, "Splice-2 comparative evaluation: electricity pricing", 1999; normalised by A. Bifet;
OpenML dataset 151, licence listed there as "Public". The file is not committed:

    python -m studies.electricity       download it to data/ (about 3 MB) and check its hash

Known quirks, all left as they are: rows are used in file order (the date column steps backwards
in a few places), the Victoria columns are constant for the first 17,424 rows, and the label
(price up or down against its own trailing 24 hour average) repeats from one row to the next far
more often than independent draws would.
"""

import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://openml.org/data/v1/download/2419/electricity.arff"
SHA256 = "2d86fbc74c69a5c04bcde0119bce280dd6d8efa0115987edc75b77ccf024d7f2"
PATH = Path(__file__).resolve().parents[1] / "data" / "electricity.arff"
COLUMNS = ("date", "day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer", "class")
ROWS_PER_DAY = 48


def check(raw, sha256=SHA256):
    found = hashlib.sha256(raw).hexdigest()
    if found != sha256:
        raise ValueError(f"electricity.arff has SHA-256 {found}, expected {sha256}")


def fetch(path=PATH):
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response:
            raw = response.read(10_000_000)
        check(raw)
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
    return path


def parse(text):
    """Return the columns of the ARFF as arrays; `class` becomes 1 for UP."""
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("%")]
    names = tuple(line.split()[1] for line in lines if line.lower().startswith("@attribute"))
    if names != COLUMNS:
        raise ValueError(f"unexpected columns {names}")
    start = next(i for i, line in enumerate(lines) if line.lower() == "@data") + 1
    cells = [line.split(",") for line in lines[start:]]
    out = {name: np.array([float(row[i]) for row in cells]) for i, name in enumerate(COLUMNS[:-1])}
    out["class"] = np.array([int(row[-1] == "UP") for row in cells])
    return out


def load(path=PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run python -m studies.electricity")
    raw = path.read_bytes()
    check(raw)
    return parse(raw.decode())


if __name__ == "__main__":
    print(fetch())
