"""Angles and centre of mass from the 3D body.

* The report's angle metrics come from lift3d.angles on the body's joints in CAMERA coordinates, so the same
  definitions and the same view-plane check apply whichever estimator made the body.
* The viewer and body3d.json get per-frame series in the pitch frame (y up, +z down the pitch): knees, elbow, trunk
  flexion and lateral flexion, shoulder and hip line rotation, and the centre of mass (de Leva 1996 segment masses)
  with its velocity.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.pipeline.body3d.rig import Rig

# rig joint names (SMPL/SMPL-X or the lifted H36M skeleton) → Human3.6M names used by lift3d
TO_H36M = {
    "pelvis": ("pelvis",), "r_hip": ("right_hip", "r_hip"), "r_knee": ("right_knee", "r_knee"),
    "r_ankle": ("right_ankle", "r_ankle"), "l_hip": ("left_hip", "l_hip"), "l_knee": ("left_knee", "l_knee"),
    "l_ankle": ("left_ankle", "l_ankle"), "spine": ("spine2", "spine"), "thorax": ("neck", "thorax"),
    "nose": ("nose", "head"), "head": ("head",), "l_shoulder": ("left_shoulder", "l_shoulder"),
    "l_elbow": ("left_elbow", "l_elbow"), "l_wrist": ("left_wrist", "l_wrist"),
    "r_shoulder": ("right_shoulder", "r_shoulder"), "r_elbow": ("right_elbow", "r_elbow"),
    "r_wrist": ("right_wrist", "r_wrist")}
H36M = list(TO_H36M)


def to_h36m(joints: np.ndarray, names: list[str]) -> np.ndarray:
    """(L, J, 3) rig joints → (L, 17, 3) in the Human3.6M order."""
    out = np.full(joints.shape[:1] + (17, 3), np.nan)
    for i, h in enumerate(H36M):
        for cand in TO_H36M[h]:
            if cand in names:
                out[:, i] = joints[:, names.index(cand)]
                break
    return out


def _j(pos: np.ndarray, names: list[str], *cands: str) -> np.ndarray:
    for c in cands:
        if c in names:
            return pos[:, names.index(c)]
    return np.full(pos.shape[:1] + (3,), np.nan)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    u, v = a - b, c - b
    cos = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


SEG = [  # (proximal, distal, mass fraction, COM fraction from proximal) — de Leva (1996), Table 4 (male)
    (("neck", "thorax"), ("head", "nose"), 0.0694, 0.5),
    (("neck", "thorax"), ("pelvis",), 0.4346, 0.5138)]
for _s, _p in (("left", "l"), ("right", "r")):
    SEG += [((f"{_s}_shoulder", f"{_p}_shoulder"), (f"{_s}_elbow", f"{_p}_elbow"), 0.0271, 0.5772),
            ((f"{_s}_elbow", f"{_p}_elbow"), (f"{_s}_wrist", f"{_p}_wrist"), 0.0162, 0.4574),
            ((f"{_s}_wrist", f"{_p}_wrist"), (f"{_s}_wrist", f"{_p}_wrist"), 0.0061, 0.0),
            ((f"{_s}_hip", f"{_p}_hip"), (f"{_s}_knee", f"{_p}_knee"), 0.1416, 0.4095),
            ((f"{_s}_knee", f"{_p}_knee"), (f"{_s}_ankle", f"{_p}_ankle"), 0.0433, 0.4459),
            ((f"{_s}_ankle", f"{_p}_ankle"), (f"{_s}_foot", f"{_p}_ankle"), 0.0137, 0.5)]


def com(pos: np.ndarray, names: list[str]) -> np.ndarray:
    acc = np.zeros(pos.shape[:1] + (3,))
    mass = 0.0
    for prox, dist, m, frac in SEG:
        a, b = _j(pos, names, *prox), _j(pos, names, *dist)
        acc += m * (a + frac * (b - a))
        mass += m
    return acc / mass


def series(rig: Rig, front: str, back: str, bowling_arm: str) -> tuple[np.ndarray, dict, dict]:
    """(world joint positions (L, J, 3), {angle name: (L,) degrees}, {"com": (L, 3), "com_velocity": (L, 3)})."""
    pos, _ = rig.world()
    n = rig.names
    f, b, arm = front, back, bowling_arm

    def J(side: str, part: str) -> np.ndarray:
        return _j(pos, n, f"{side}_{part}", f"{side[0]}_{part}")

    pel = _j(pos, n, "pelvis")
    tho = _j(pos, n, "neck", "thorax")
    trunk = tho - pel
    lat = np.cross(np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))  # +x: the bowler's left when facing down the pitch
    sh = J("left", "shoulder") - J("right", "shoulder")
    hp = J("left", "hip") - J("right", "hip")
    yaw = lambda v: np.degrees(np.arctan2(v[:, 2], v[:, 0]))  # noqa: E731  line angle about the vertical
    ang = {
        "front_knee": _angle(J(f, "hip"), J(f, "knee"), J(f, "ankle")),
        "back_knee": _angle(J(b, "hip"), J(b, "knee"), J(b, "ankle")),
        "bowling_elbow": _angle(J(arm, "shoulder"), J(arm, "elbow"), J(arm, "wrist")),
        "trunk_flexion": np.degrees(np.arctan2(trunk[:, 2], trunk[:, 1])),
        "trunk_lateral_flexion": np.degrees(np.arctan2(trunk @ lat, trunk[:, 1])),
        "shoulder_line": yaw(sh), "hip_line": yaw(hp),
    }
    ang["hip_shoulder_separation"] = ((ang["hip_line"] - ang["shoulder_line"] + 180) % 360) - 180
    c = com(pos, n)
    v = np.gradient(c, axis=0) * rig.fps
    return pos, ang, {"com": c, "com_velocity": v}


def agreement(report: dict) -> list[dict]:
    """3D vs 2D per angle metric where both exist (from lift3d.apply_sources' report)."""
    rows = []
    for k, r in report.items():
        if r.get("2d") is None or r.get("3d") is None:
            continue
        d = r["3d"] - r["2d"]
        rows.append({"metric": k, "value_3d": r["3d"], "value_2d": r["2d"], "difference": round(d, 1),
                     "agree": abs(d) <= 7.0, "plane_offset_deg": r.get("plane_offset_deg")})
    return rows


def full_length(cam: np.ndarray, names: list[str], a: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Camera-frame joints of the window → (n, 17, 3) H36M over the whole clip (NaN outside) + covered mask."""
    xyz = np.full((n, 17, 3), np.nan)
    h = to_h36m(cam, names)
    xyz[a:a + len(h)] = h
    cov = np.zeros(n, bool)
    cov[a:a + len(h)] = True
    return xyz, cov


def rnd_list(x: Optional[np.ndarray], d: int = 3):
    if x is None:
        return None
    return np.where(np.isfinite(x), np.round(x, d), np.nan).tolist()
