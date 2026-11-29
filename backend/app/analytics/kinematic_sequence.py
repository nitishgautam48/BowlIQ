"""Kinematic sequence: angular velocity of the pelvis, trunk, shoulder line and bowling arm through the delivery,
their peak times relative to front foot contact (FFC) and the order of the peaks.

Segments and angles
  pelvis         rotation of the hip line about the vertical (3D)
  trunk          flexion of the mid-hip → mid-shoulder line in the plane of the run (2D side-on; 3D when lifted)
  shoulder line  rotation of the shoulder line about the vertical (3D)
  bowling arm    rotation of the shoulder → wrist line in the plane of the run (the arm's circle)

Efficient fast bowlers sequence proximal to distal: pelvis, then trunk, then shoulders, then arm, each peak later and
faster than the last (Ferdinands et al. 2010; Worthington et al. 2013). The sequencing score is the share of segment
pairs whose peaks come in that order (0–100). The pelvis and shoulder-line rotations need the 3D pose: without it
only trunk and arm are timed and the confidence is Low.
"""
from __future__ import annotations

from itertools import pairwise
from typing import Optional

import numpy as np

from app.analytics.trace import DeliveryTrace
from app.analytics.util import derivative, rnd, smooth, unwrap_deg, window

ORDER = ["pelvis", "trunk", "shoulders", "arm"]
NAMES = {"pelvis": "Pelvis rotation", "trunk": "Trunk flexion", "shoulders": "Shoulder-line rotation",
         "arm": "Bowling arm"}
TIE_MS = 10.0
MIN_FPS = 60  # peaks closer than this count as in order either way
SMOOTH_S = 0.03


def _yaw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation about the vertical of the line a → b (y-up 3D): degrees in the ground plane."""
    d = b - a
    return np.degrees(np.arctan2(d[:, 2], d[:, 0]))


def _pitch(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Angle of lower → upper in the x/y plane (forward = +x, up = +y), degrees from vertical, signed forward."""
    d = upper - lower
    return np.degrees(np.arctan2(d[:, 0], d[:, 1]))


def angles(tr: DeliveryTrace) -> dict[str, Optional[np.ndarray]]:
    """Per-frame segment angles (degrees, unwrapped); None when the segment can't be measured."""
    side = tr.bowling_arm
    out: dict[str, Optional[np.ndarray]] = {k: None for k in ORDER}
    mh = 0.5 * (tr.joint("left_hip") + tr.joint("right_hip"))
    ms = 0.5 * (tr.joint("left_shoulder") + tr.joint("right_shoulder"))
    out["trunk"] = unwrap_deg(_pitch(mh, ms))
    out["arm"] = unwrap_deg(_pitch(tr.joint(f"{side}_shoulder"), tr.joint(f"{side}_wrist")))
    if tr.has_3d:
        s = side[0]
        o = "l" if s == "r" else "r"
        out["pelvis"] = unwrap_deg(_yaw(tr.j3(f"{o}_hip"), tr.j3(f"{s}_hip")))
        out["shoulders"] = unwrap_deg(_yaw(tr.j3(f"{o}_shoulder"), tr.j3(f"{s}_shoulder")))
    return out


def analyse(tr: DeliveryTrace) -> dict:
    """{segments: {name: {peak_deg_s, peak_ms_from_ffc, frame}}, order, expected, score, magnitudes_increase,
    confidence, reason}."""
    ev = tr.events
    fps = tr.fps
    win = window(tr.n, ev["bfc"] - 0.10 * fps, ev["release"] + 0.05 * fps)
    segs = {}
    curves: dict[str, list[list[float]]] = {}
    for k, a in angles(tr).items():
        if a is None or np.isfinite(a[win]).sum() < 3:
            continue
        w = smooth(derivative(smooth(a, fps, SMOOTH_S), fps), fps, SMOOTH_S)
        seg = np.abs(w[win])
        curves[k] = [[rnd((win.start + i - ev["ffc"]) / fps * 1000.0, 1), rnd(v, 0)]
                     for i, v in enumerate(seg) if np.isfinite(v)]  # (ms from FFC, |angular velocity| deg/s)
        if not np.isfinite(seg).any():
            continue
        i = int(np.nanargmax(seg))
        f = win.start + i
        segs[k] = {"name": NAMES[k], "peak_deg_s": rnd(seg[i], 0), "frame": f,
                   "peak_ms_from_ffc": rnd((f - ev["ffc"]) / fps * 1000.0, 0)}
    present = [k for k in ORDER if k in segs]
    order = sorted(present, key=lambda k: segs[k]["peak_ms_from_ffc"])
    pairs = [(a, b) for i, a in enumerate(present) for b in present[i + 1:]]
    ok = sum(1 for a, b in pairs if segs[a]["peak_ms_from_ffc"] <= segs[b]["peak_ms_from_ffc"] + TIE_MS)
    score = round(100.0 * ok / len(pairs)) if pairs else None
    mags = [segs[k]["peak_deg_s"] for k in present]
    inc = all(x <= y for x, y in pairwise(mags)) if len(mags) >= 2 else None
    full = len(present) == 4
    conf = "High" if full and tr.view == "side-on" else ("Medium" if full else "Low")
    reason = ("All four segments timed (3D pose for the rotations)." if full else
              "Without the 3D pose only the trunk and bowling arm can be timed; pelvis and shoulder rotations need it.")
    if tr.fps < MIN_FPS:  # segment peaks are 20–50 ms apart: at 30 fps a frame is 33 ms, so the order is a guess
        conf = "Low"
        reason += f" Filmed at {tr.fps:.0f} fps: frames are {1000 / tr.fps:.0f} ms apart, about the gap between the " \
                  f"peaks, so their order isn't reliable (film at {MIN_FPS}+ fps)."
    return {"segments": segs, "curves": curves, "order": order, "expected": [k for k in ORDER if k in segs], "score": score,
            "proximal_to_distal": bool(score == 100) if score is not None else None,
            "magnitudes_increase": inc, "confidence": conf, "reason": reason}


def summarise(results: list[dict]) -> Optional[dict]:
    """Session view: median score, the most common peak order, median peak time per segment."""
    rs = [r for r in results if r and r.get("score") is not None]
    if not rs:
        return None
    orders = [tuple(r["order"]) for r in rs]
    common = max(set(orders), key=orders.count)
    seg_t = {k: [r["segments"][k]["peak_ms_from_ffc"] for r in rs if k in r["segments"]] for k in ORDER}
    seg_v = {k: [r["segments"][k]["peak_deg_s"] for r in rs if k in r["segments"]] for k in ORDER}
    grid = np.arange(-300.0, 155.0, 5.0)  # ms from FFC: the session's typical curve = per-time median over balls
    typ: dict[str, list[list[float]]] = {}
    for k in ORDER:
        rows = []
        for r in rs:
            c = (r.get("curves") or {}).get(k)
            if c and len(c) >= 3:
                t, v = np.array(c, float).T
                rows.append(np.where((grid >= t.min()) & (grid <= t.max()), np.interp(grid, t, v), np.nan))
        if rows:
            with np.errstate(all="ignore"):
                med = np.nanmedian(np.array(rows), axis=0)
            typ[k] = [[float(g), rnd(m, 0)] for g, m in zip(grid, med, strict=True) if np.isfinite(m)]
    return {"median_score": rnd(np.median([r["score"] for r in rs]), 0), "deliveries": len(rs), "curves": typ,
            "typical_order": list(common), "typical_order_share": rnd(orders.count(common) / len(rs), 2),
            "peak_ms_from_ffc": {k: rnd(np.median(v), 0) for k, v in seg_t.items() if v},
            "peak_deg_s": {k: rnd(np.median(v), 0) for k, v in seg_v.items() if v},
            "proximal_to_distal_share": rnd(np.mean([bool(r["proximal_to_distal"]) for r in rs]), 2)}
