"""Fatigue / drift within a session: the linear trend of each metric (and ball speed) against ball number.

A metric is flagged when the trend is statistically significant (two-sided p < P_MAX, ordinary least squares) AND
large: the fitted change from the first to the last ball is at least DRIFT_SD of the metric's spread. Needs
MIN_BALLS deliveries with the metric. Ball speed falling over a session is the classic fatigue sign; technique
metrics drifting (front knee collapsing, release height dropping) often come with it.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats

from app.analytics.util import rnd

P_MAX = 0.05
DRIFT_SD = 0.5
MIN_BALLS = 8


def trend(balls: list[int], values: list[Optional[float]]) -> Optional[dict]:
    x = np.array([b for b, v in zip(balls, values, strict=True) if v is not None and np.isfinite(v)], float)
    y = np.array([v for v in values if v is not None and np.isfinite(v)], float)
    if len(y) < MIN_BALLS or np.ptp(x) == 0:
        return None
    r = stats.linregress(x, y)
    change = float(r.slope * (x.max() - x.min()))
    sd = float(np.std(y, ddof=1))
    flagged = bool(r.pvalue < P_MAX and sd > 0 and abs(change) >= DRIFT_SD * sd)
    return {"slope_per_ball": rnd(r.slope, 4), "change_first_to_last": rnd(change, 2), "p_value": rnd(r.pvalue, 4),
            "r": rnd(r.rvalue, 3), "n": int(len(y)), "sd": rnd(sd, 2), "flagged": flagged,
            "direction": "rising" if change > 0 else "falling"}


def analyse(balls: list[int], metrics: list[dict[str, Optional[float]]], speeds: list[Optional[float]],
            names: dict[str, str] | None = None) -> dict:
    """balls: ball numbers; metrics: one {key: value} per ball; speeds: km/h or None."""
    names = names or {}
    out: dict = {"metrics": {}, "flags": []}
    keys = sorted({k for m in metrics for k in m})
    for k in keys:
        t = trend(balls, [m.get(k) for m in metrics])
        if t:
            out["metrics"][k] = t
            if t["flagged"]:
                out["flags"].append({"metric": k, "name": names.get(k, k), **t,
                                     "text": f"{names.get(k, k)} {t['direction']} through the session "
                                             f"({t['change_first_to_last']:+g} from first to last ball, p = {t['p_value']:.3f})."})
    sp = trend(balls, speeds)
    out["ball_speed"] = sp
    if sp and sp["flagged"]:
        out["flags"].insert(0, {"metric": "ball_speed_kmh", "name": "Ball speed", **sp,
                                "text": f"Ball speed {sp['direction']} through the session ({sp['change_first_to_last']:+g} "
                                        f"km/h from first to last ball, p = {sp['p_value']:.3f})."})
    return out
