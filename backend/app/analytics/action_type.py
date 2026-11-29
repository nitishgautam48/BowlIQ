"""Bowling action type from the shoulder and hip alignment at back foot contact (BFC) and the shoulder
counter-rotation, after Portus, Mason, Elliott, Pfitzner & Done (2004), Sports Biomechanics 3(2):263-284.

Alignment here is the angle between a line (shoulders or hips) and the line of the pitch, seen from above:
0° = the line points down the pitch (side-on), 90° = square to the pitch (front-on). Portus et al. express the same
thing as 180° = side-on and their bands map to:

  side-on     shoulder alignment < 30°  (Portus: < 210°)
  semi-open   30–60°                    (210–240°)
  front-on    > 60°                     (> 240°)
  mixed       shoulder counter-rotation ≥ 30°, or the hips and shoulders more than 30° apart at BFC
              (one of them side-on and the other front-on) — the action linked to lower-back stress injury

The angles need the 3D pose. Without it, the shoulder alignment is estimated from how foreshortened the shoulder
line looks in a side-on clip (cos α = apparent width / full width): confidence Low.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.analytics.trace import DeliveryTrace
from app.analytics.util import rnd

SIDE_ON_MAX = 30.0
FRONT_ON_MIN = 60.0
MIXED_SCR = 30.0
MIXED_SEPARATION = 30.0


def classify(shoulder_bfc: Optional[float], hip_bfc: Optional[float], scr: Optional[float]) -> tuple[Optional[str], str]:
    """(action type, reason) from alignments in degrees (0 side-on … 90 front-on) and counter-rotation."""
    if shoulder_bfc is None:
        return None, "Shoulder alignment at back foot contact couldn't be measured."
    sep = None if hip_bfc is None else hip_bfc - shoulder_bfc
    if scr is not None and scr >= MIXED_SCR:
        return "mixed", f"Shoulder counter-rotation {scr:.0f}° (≥ {MIXED_SCR:.0f}°)."
    if sep is not None and abs(sep) >= MIXED_SEPARATION:
        return "mixed", f"Hips and shoulders {abs(sep):.0f}° apart at back foot contact (≥ {MIXED_SEPARATION:.0f}°)."
    if shoulder_bfc < SIDE_ON_MAX:
        return "side-on", f"Shoulder alignment {shoulder_bfc:.0f}° from the line of the pitch at back foot contact."
    if shoulder_bfc > FRONT_ON_MIN:
        return "front-on", f"Shoulder alignment {shoulder_bfc:.0f}° (more than {FRONT_ON_MIN:.0f}°: square to the pitch)."
    return "semi-open", f"Shoulder alignment {shoulder_bfc:.0f}° (between {SIDE_ON_MAX:.0f}° and {FRONT_ON_MIN:.0f}°)."


def _alignment(line: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """Acute angle (0–90°) between each frame's line and the pitch direction, both projected on the ground (x, z)."""
    a = line[:, [0, 2]]
    p = pitch[[0, 2]] / (np.linalg.norm(pitch[[0, 2]]) + 1e-9)
    cos = np.abs(a @ p) / (np.linalg.norm(a, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, 0, 1)))


def analyse(tr: DeliveryTrace) -> dict:
    ev = tr.events
    bfc, ffc = ev["bfc"], ev["ffc"]
    if tr.has_3d:
        fl, bl = tr.front_leg[0], tr.back_leg[0]
        pitch = tr.j3(f"{fl}_ankle")[ffc] - tr.j3(f"{bl}_ankle")[ffc]
        if np.isfinite(pitch).all() and np.linalg.norm(pitch[[0, 2]]) > 1e-6:
            sh = _alignment(tr.j3("r_shoulder") - tr.j3("l_shoulder"), pitch)
            hp = _alignment(tr.j3("r_hip") - tr.j3("l_hip"), pitch)
            s_b, h_b = float(sh[bfc]), float(hp[bfc])
            seg = sh[bfc:ffc + 1]
            scr = float(s_b - np.nanmin(seg)) if np.isfinite(seg).any() else None  # turning further side-on after BFC
            kind, why = classify(s_b, h_b, scr)
            return {"type": kind, "shoulder_alignment_bfc": rnd(s_b, 1), "hip_alignment_bfc": rnd(h_b, 1),
                    "hip_shoulder_separation_bfc": rnd(h_b - s_b, 1), "shoulder_counter_rotation": rnd(scr, 1),
                    "source": "3D lifted", "confidence": "Medium", "reason": why}
    if tr.view != "side-on":
        return {"type": None, "source": None, "confidence": None,
                "reason": "Needs the 3D pose or a side-on clip to estimate the shoulder alignment."}
    w = np.abs(tr.joint("right_shoulder")[:, 0] - tr.joint("left_shoulder")[:, 0])
    full = np.nanpercentile(w, 95) if np.isfinite(w).sum() >= 5 else np.nan
    if not (np.isfinite(full) and full > 0 and np.isfinite(w[bfc])):
        return {"type": None, "source": None, "confidence": None, "reason": "Shoulders not visible at back foot contact."}
    s_b = float(np.degrees(np.arccos(np.clip(w[bfc] / full, 0, 1))))
    kind, why = classify(s_b, None, None)
    return {"type": kind, "shoulder_alignment_bfc": rnd(s_b, 1), "hip_alignment_bfc": None,
            "hip_shoulder_separation_bfc": None, "shoulder_counter_rotation": None, "source": "2D side-on (estimated)",
            "confidence": "Low", "reason": why + " Estimated from the shoulder line's foreshortening without 3D; "
                                                 "mixed actions can't be detected this way."}


def summarise(results: list[dict]) -> Optional[dict]:
    rs = [r for r in results if r and r.get("type")]
    if not rs:
        return None
    types = [r["type"] for r in rs]
    common = max(set(types), key=types.count)
    return {"type": common, "share": rnd(types.count(common) / len(rs), 2), "deliveries": len(rs),
            "counts": {t: types.count(t) for t in sorted(set(types))},
            "low_confidence": all(r.get("confidence") == "Low" for r in rs)}
