"""Model and evaluation-set formats.

Both are data only. Loading an artifact never executes code from it, which matters because the
serving process loads whatever the registry points at.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FORMAT = "modelgate.linear/v1"


@dataclass(frozen=True)
class LinearModel:
    """Standardised logistic model: p = sigmoid(coef . (x - mean) / scale + intercept)."""

    features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def __post_init__(self) -> None:
        d = len(self.features)
        if d == 0 or len(set(self.features)) != d:
            raise ValueError("feature names must be non-empty and unique")
        for name in ("mean", "scale", "coef"):
            v = np.asarray(getattr(self, name), dtype=float)
            if v.shape != (d,) or not np.isfinite(v).all():
                raise ValueError(f"{name} must be {d} finite numbers")
            object.__setattr__(self, name, v)
        if (self.scale <= 0).any():
            raise ValueError("scale must be positive")
        if not np.isfinite(self.intercept):
            raise ValueError("intercept must be finite")

    def predict(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != len(self.features):
            raise ValueError(f"expected shape (n, {len(self.features)})")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        z = ((x - self.mean) / self.scale) @ self.coef + self.intercept
        return np.exp(-np.logaddexp(0.0, -z))

    def to_bytes(self) -> bytes:
        doc = {
            "format": FORMAT,
            "features": list(self.features),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
        }
        return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()

    @classmethod
    def from_bytes(cls, raw: bytes) -> LinearModel:
        doc = json.loads(raw)
        if not isinstance(doc, dict) or doc.get("format") != FORMAT:
            raise ValueError("not a modelgate linear model")
        return cls(tuple(doc["features"]), doc["mean"], doc["scale"], doc["coef"], doc["intercept"])


@dataclass(frozen=True)
class EvalSet:
    """Labelled holdout. `slices` maps a slice column name to one group label per row."""

    features: tuple[str, ...]
    x: np.ndarray
    y: np.ndarray
    slices: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x = np.asarray(self.x, dtype=float)
        y = np.asarray(self.y)
        if x.ndim != 2 or x.shape != (len(y), len(self.features)):
            raise ValueError("x must be (n_rows, n_features)")
        if not np.isfinite(x).all():
            raise ValueError("features must be finite")
        if not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be 0 or 1")
        slices = {k: np.asarray(v).astype(str) for k, v in self.slices.items()}
        if any(v.shape != y.shape for v in slices.values()):
            raise ValueError("every slice needs one label per row")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y.astype(int))
        object.__setattr__(self, "slices", slices)

    def columns(self, names: tuple[str, ...]) -> np.ndarray:
        missing = [n for n in names if n not in self.features]
        if missing:
            raise ValueError(f"evaluation set lacks features {missing}")
        return self.x[:, [self.features.index(n) for n in names]]

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        arrays: dict[str, Any] = {f"slice:{k}": v for k, v in self.slices.items()}
        arrays.update(features=np.array(self.features), x=self.x, y=self.y)
        np.savez(buf, **arrays)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> EvalSet:
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            slices = {k[6:]: z[k] for k in z.files if k.startswith("slice:")}
            return cls(tuple(str(f) for f in z["features"]), z["x"], z["y"], slices)
