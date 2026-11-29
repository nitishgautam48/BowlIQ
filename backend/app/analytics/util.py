"""Small numeric helpers shared by the analytics modules."""
from __future__ import annotations

from typing import Optional

import numpy as np


def smooth(x: np.ndarray, fps: float, seconds: float) -> np.ndarray:
    """Centred moving average over `seconds` (odd window), NaN-aware: NaNs stay NaN, neighbours ignore them."""
    x = np.asarray(x, float)
    k = int(round(seconds * fps)) | 1
    if k <= 1 or len(x) < k:
        return x.copy()
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    ker = np.ones(k)
    num = np.apply_along_axis(lambda c: np.convolve(c, ker, mode="same"), 0, v)
    den = np.apply_along_axis(lambda c: np.convolve(c, ker, mode="same"), 0, ok.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


def derivative(x: np.ndarray, fps: float) -> np.ndarray:
    """d/dt along axis 0 (per second), NaN where a neighbour is missing."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.full_like(x, np.nan)
    return np.gradient(x, axis=0) * fps


def unwrap_deg(a: np.ndarray) -> np.ndarray:
    """Unwrap an angle series in degrees across NaN gaps."""
    a = np.asarray(a, float)
    out = np.full_like(a, np.nan)
    ok = np.isfinite(a)
    if ok.any():
        out[ok] = np.degrees(np.unwrap(np.radians(a[ok])))
    return out


def window(n: int, a: float, b: float) -> slice:
    return slice(max(0, int(round(a))), min(n, int(round(b)) + 1))


def finite(values) -> np.ndarray:
    v = np.asarray([x for x in values if x is not None], float)
    return v[np.isfinite(v)]


def median_iqr(values) -> Optional[dict]:
    v = finite(values)
    if len(v) == 0:
        return None
    q1, q3 = np.percentile(v, [25, 75])
    return {"median": float(np.median(v)), "iqr": float(q3 - q1), "q1": float(q1), "q3": float(q3), "n": int(len(v))}


def rnd(x, d: int = 2):
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    return round(xf, d) if np.isfinite(xf) else None
