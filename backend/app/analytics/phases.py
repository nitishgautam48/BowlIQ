"""Phase durations of a delivery:

  run-up (last 5 strides)  from the 6th-last run-up foot contact to the last one before the gather
  gather                   from that last run-up contact (the take-off into the bound) to back foot contact (BFC)
  delivery stride          BFC → front foot contact (FFC)
  front foot contact       FFC → release
  follow-through           release → when the body has slowed to FOLLOW_STOP of its forward speed at release

Foot contacts are where a foot stays nearly still (forward speed under PLANT_BH_S body heights per second) for at
least PLANT_MIN_S while the body moves on. A delivery clip starts about 1.5 s before BFC, so fewer than 5 run-up
strides may be visible; the result says how many were found.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.analytics.com import com_series
from app.analytics.trace import DeliveryTrace
from app.analytics.util import derivative, rnd, smooth

PLANT_BH_S = 0.6
PLANT_MIN_S = 0.03
FOLLOW_STOP = 0.35
STRIDES = 5


def contacts(tr: DeliveryTrace, side: str) -> list[int]:
    """Frames where this foot lands (start of each planted spell)."""
    import warnings
    pts = [tr.joint(f"{side}_{p}") for p in ("ankle", "heel", "foot_index")]
    with warnings.catch_warnings():  # frames with no foot point at all stay NaN, as intended
        warnings.simplefilter("ignore", RuntimeWarning)
        foot = np.nanmean(np.stack(pts), axis=0)
    vx = np.abs(smooth(derivative(foot[:, 0], tr.fps), tr.fps, 0.03)) / tr.body_height_px
    planted = vx < PLANT_BH_S
    planted &= np.isfinite(vx)
    k = max(1, int(round(PLANT_MIN_S * tr.fps)))
    out, f = [], 0
    while f < tr.n:
        if planted[f]:
            g = f
            while g < tr.n and planted[g]:
                g += 1
            if g - f >= k:
                out.append(f)
            f = g
        else:
            f += 1
    return out


def analyse(tr: DeliveryTrace) -> dict:
    fps = tr.fps
    ev = tr.events
    bfc, ffc, rel = ev["bfc"], ev["ffc"], ev["release"]
    tol = max(2, int(0.05 * fps))
    allc = sorted({c for s in ("left", "right") for c in contacts(tr, s) if c < bfc - tol})
    # merge contacts closer than 0.1 s (heel and toe of one landing)
    merged: list[int] = []
    for c in allc:
        if not merged or c - merged[-1] > 0.1 * fps:
            merged.append(c)
    ms = lambda a, b: rnd((b - a) / fps * 1000.0, 0)  # noqa: E731
    out: dict = {"gather_ms": None, "runup_last_strides_ms": None, "runup_strides_found": 0,
                 "delivery_stride_ms": ms(bfc, ffc), "front_foot_contact_ms": ms(ffc, rel),
                 "follow_through_ms": None, "follow_through_complete": False}
    if merged:
        last = merged[-1]
        out["gather_ms"] = ms(last, bfc)
        k = min(STRIDES, len(merged) - 1)
        out["runup_strides_found"] = k
        if k >= 1:
            out["runup_last_strides_ms"] = ms(merged[-1 - k], last)
            out["runup_mean_stride_ms"] = rnd((last - merged[-1 - k]) / k / fps * 1000.0, 0)
    com = smooth(com_series(tr), fps, 0.04)
    vx = smooth(derivative(com[:, 0], fps), fps, 0.04)
    if 0 <= rel < tr.n and np.isfinite(vx[rel]) and vx[rel] > 0:
        after = np.where(vx[rel:] < FOLLOW_STOP * vx[rel])[0]
        if len(after):
            out["follow_through_ms"] = ms(rel, rel + int(after[0]))
            out["follow_through_complete"] = True
        else:
            out["follow_through_ms"] = ms(rel, tr.n - 1)  # clip ends first: a lower bound
    out["confidence"] = "Medium" if tr.view == "side-on" and out["runup_strides_found"] >= 2 else "Low"
    return out


def summarise(results: list[dict]) -> Optional[dict]:
    rs = [r for r in results if r]
    if not rs:
        return None
    keys = ["runup_last_strides_ms", "runup_mean_stride_ms", "gather_ms", "delivery_stride_ms", "front_foot_contact_ms",
            "follow_through_ms"]
    out = {}
    for k in keys:
        v = [r.get(k) for r in rs if r.get(k) is not None]
        if v:
            out[k] = {"median": rnd(np.median(v), 0), "sd": rnd(np.std(v, ddof=1), 0) if len(v) > 1 else None, "n": len(v)}
    return out
