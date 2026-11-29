"""Whole-body centre of mass (COM) from segment-mass tables: de Leva (1996), J Biomech 29(9), Table 4 (adjusted
Zatsiorsky–Seluyanov parameters, male; the female table differs by < 2 % of body mass per segment).

Each segment's mass (fraction of body mass) sits at a fixed fraction of its length from the proximal joint. The COM
is their mass-weighted mean, per frame, in the plane of the run (side-on 2D; the depth axis adds little to a forward
velocity). Frames missing segments carrying more than MAX_MISSING of the body mass are left out.

Reported: horizontal (forward) and vertical COM velocity at BFC, FFC and release, and the braking ratio during front
foot contact = share of the forward COM speed at FFC lost by release. Velocities are in m/s when the bowler's height
is known, otherwise in body heights per second.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.analytics.trace import DeliveryTrace
from app.analytics.util import derivative, rnd, smooth

# (name, proximal joint(s), distal joint(s), mass fraction, COM fraction from proximal)
SEGMENTS = [
    ("head_neck", ("mid_shoulder",), ("nose",), 0.0694, 1.00),  # COM near the head's centre ≈ the nose level
    ("trunk", ("mid_shoulder",), ("mid_hip",), 0.4346, 0.5138),
]
for _s in ("left", "right"):
    SEGMENTS += [
        (f"{_s}_upper_arm", (f"{_s}_shoulder",), (f"{_s}_elbow",), 0.0271, 0.5772),
        (f"{_s}_forearm", (f"{_s}_elbow",), (f"{_s}_wrist",), 0.0162, 0.4574),
        (f"{_s}_hand", (f"{_s}_wrist",), (f"{_s}_wrist",), 0.0061, 0.0),
        (f"{_s}_thigh", (f"{_s}_hip",), (f"{_s}_knee",), 0.1416, 0.4095),
        (f"{_s}_shank", (f"{_s}_knee",), (f"{_s}_ankle",), 0.0433, 0.4459),
        (f"{_s}_foot", (f"{_s}_heel",), (f"{_s}_foot_index",), 0.0137, 0.4415),
    ]
MAX_MISSING = 0.10
SMOOTH_S = 0.04


def _point(tr: DeliveryTrace, names: tuple[str, ...]) -> np.ndarray:
    n = names[0]
    if n == "mid_shoulder":
        return 0.5 * (tr.joint("left_shoulder") + tr.joint("right_shoulder"))
    if n == "mid_hip":
        return 0.5 * (tr.joint("left_hip") + tr.joint("right_hip"))
    return tr.joint(n)


def com_series(tr: DeliveryTrace) -> np.ndarray:
    """(F, 2) COM in the analysis frame (px, forward +x, up +y); NaN where too much of the body is missing."""
    acc = np.zeros((tr.n, 2))
    mass = np.zeros(tr.n)
    for _name, prox, dist, m, frac in SEGMENTS:
        a, b = _point(tr, prox), _point(tr, dist)
        c = a + frac * (b - a)
        ok = np.isfinite(c).all(axis=1)
        acc[ok] += m * c[ok]
        mass[ok] += m
    out = np.full((tr.n, 2), np.nan)
    good = mass >= 1.0 - MAX_MISSING
    out[good] = acc[good] / mass[good, None]
    return out


def analyse(tr: DeliveryTrace) -> dict:
    com = smooth(com_series(tr), tr.fps, SMOOTH_S)
    v = smooth(derivative(com, tr.fps), tr.fps, SMOOTH_S)
    v = tr.to_metres(v)
    unit = "m/s" if tr.length_unit == "m" else "BH/s"

    def at(f: int) -> Optional[dict]:
        if not (0 <= f < tr.n) or not np.isfinite(v[f]).all():
            return None
        return {"forward": rnd(v[f, 0], 2), "vertical": rnd(v[f, 1], 2), "frame": int(f)}

    ev = tr.events
    out = {"unit": unit, "bfc": at(ev["bfc"]), "ffc": at(ev["ffc"]), "release": at(ev["release"])}
    braking = None
    if out["ffc"] and out["release"] and out["ffc"]["forward"] and out["ffc"]["forward"] > 0:
        braking = (out["ffc"]["forward"] - out["release"]["forward"]) / out["ffc"]["forward"]
    out["braking_ratio"] = rnd(braking, 3)
    out["confidence"] = "Medium" if tr.view == "side-on" else "Low"
    out["reason"] = ("Centre of mass from de Leva (1996) segment masses in the side-on plane." if tr.view == "side-on"
                     else "The camera isn't side-on, so forward COM velocity is foreshortened.")
    return out
