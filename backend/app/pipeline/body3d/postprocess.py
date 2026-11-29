"""Post-processing of a reconstructed body (any estimator):

  scale        uniform scale so the body's standing height equals the bowler's height (profile / upload; else the
               default, stated in the result)
  limits       anatomical limits on joint rotations: knees and elbows are hinges (flexion up to hinge_max, at most
               hinge_off_axis_max of sideways bend or twist), the spine and neck have tighter ranges
  smoothing    One-Euro filter on each joint's ROTATION (quaternions: adaptive slerp, forward then backward for zero
               lag), never on positions, so bone lengths stay fixed and the fast bowling arm isn't blunted
  ground       the estimator's vertical kept; the line of the run (back foot at BFC → front foot at FFC) turned to +z
               and levelled (both feet are on the ground at their contacts), the soles on y = 0 and the front foot's
               landing just behind the popping crease on a regulation pitch (see PITCH)
  foot lock    the back foot planted from BFC to FFC and the front foot from FFC to a little after release: the root
               is shifted so the planted foot doesn't skate (the shift is held afterwards, so nothing jumps)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from app.pipeline.body3d import rig as R
from app.pipeline.params import P

B3 = P.body3d
# Regulation pitch (Laws of Cricket), metres, z along the pitch from the bowler's popping crease toward the batter
PITCH = {"popping_to_stumps": 1.22, "stumps_apart": 20.12, "return_crease_half": 1.32, "stump_height": 0.711,
         "wicket_width": 0.2286, "pitch_width": 3.05}
HINGES = {"left_knee": (1.0, 0, 0), "right_knee": (1.0, 0, 0), "left_elbow": (0, 1.0, 0), "right_elbow": (0, 1.0, 0)}
SPINE = {"spine1", "spine2", "spine3", "spine", "thorax"}
NECK = {"neck", "head", "nose"}
FEET = {"left": ("left_foot", "left_ankle", "l_ankle"), "right": ("right_foot", "right_ankle", "r_ankle")}


@dataclass
class Placement:
    scale: float
    height_m: float
    height_source: str
    contacts: dict = field(default_factory=dict)  # {"back": [a, b], "front": [a, b]} window frames
    notes: list[str] = field(default_factory=list)


def foot_index(rig: R.Rig, side: str) -> int:
    for n in FEET[side]:
        if n in rig.names:
            return rig.index(n)
    raise KeyError(side)


ANKLE_HEIGHT_M = 0.06  # ankle joint above the sole (skeletons without a mesh)


def _height_parts(rig: R.Rig) -> tuple[float, float]:
    """(part that scales with the body, fixed part in metres) of the rest-pose standing height."""
    if rig.mesh is not None:
        v = rig.mesh["vertices"]
        return float(v[:, 1].max() - v[:, 1].min()), 0.0
    rest = rig.rest_positions()
    head = rest[[rig.index(n) for n in ("head", "nose") if n in rig.names]][:, 1].max()
    feet = min(rest[foot_index(rig, "left"), 1], rest[foot_index(rig, "right"), 1])
    return float((head - feet) * 1.07), ANKLE_HEIGHT_M  # × 1.07: the head joint is below the skull top


def standing_height(rig: R.Rig) -> float:
    """Rest-pose standing height (the mesh when there is one, else head joint to the ankles, plus skull and ankle)."""
    a, b = _height_parts(rig)
    return a + b


def scale_to_height(rig: R.Rig, height_m: Optional[float]) -> tuple[R.Rig, Placement]:
    if height_m is not None and not (1.0 <= height_m <= 2.5):
        raise ValueError(f"height_m={height_m!r} isn't a human height in metres")
    h = height_m or float(B3.default_height_m)
    core, fixed = _height_parts(rig)
    s = (h - fixed) / max(core, 1e-9)
    src = "your height" if height_m else f"assumed {h:.2f} m (add your height in the profile for true scale)"
    return rig.scaled(s), Placement(scale=s, height_m=h, height_source=src)


# ───────────────────────────── joint limits ─────────────────────────────

def _clamp_angle(q: np.ndarray, max_rad: float) -> np.ndarray:
    ang = R.angle_between(q, np.array([0, 0, 0, 1.0]))
    over = ang > max_rad
    if not over.any():
        return q
    out = q.copy()
    t = np.where(over, max_rad / np.maximum(ang, 1e-9), 1.0)
    out[over] = R.slerp(np.broadcast_to([0, 0, 0, 1.0], q[over].shape), q[over], t[over])
    return out


def apply_limits(rig: R.Rig) -> tuple[R.Rig, int]:
    """Clamp joint rotations to anatomical ranges. Returns (rig, number of clamped joint-frames)."""
    L = B3.limits
    loc = rig.local.copy()
    clamped = 0
    hinge_ok = rig.mesh is not None  # SMPL axes known: knees bend about x, elbows about y
    for j, n in enumerate(rig.names):
        if rig.parents[j] < 0:
            continue
        q = loc[:, j]
        before = q.copy()
        if hinge_ok and n in HINGES:
            a = np.asarray(HINGES[n])
            proj = (q[:, :3] @ a)[:, None] * a
            twist = R.qnorm(np.concatenate([proj, q[:, 3:4]], -1))  # rotation about the hinge axis
            rest = R.qmul(R.qconj(twist), q)  # what's left: sideways bend + twist
            twist = _clamp_angle(twist, np.radians(L.hinge_max))
            rest = _clamp_angle(rest, np.radians(L.hinge_off_axis_max))
            q = R.qmul(twist, rest)
        else:
            lim = L.spine_max if n in SPINE else L.neck_max if n in NECK else L.hinge_max if "knee" in n or "elbow" in n else L.default_max
            q = _clamp_angle(q, np.radians(lim))
        clamped += int((R.angle_between(before, q) > 1e-4).sum())
        loc[:, j] = q
    return R.Rig(rig.names, rig.parents, rig.offsets, loc, rig.trans, rig.fps, rig.source, rig.mesh, dict(rig.meta)), clamped


# ───────────────────────────── One-Euro smoothing on rotations ─────────────────────────────

def _alpha(cutoff: np.ndarray | float, fps: float) -> np.ndarray | float:
    tau = 1.0 / (2 * np.pi * np.asarray(cutoff))
    return 1.0 / (1.0 + tau * fps)


def one_euro_quat(q: np.ndarray, fps: float, min_cutoff: float, beta: float, d_cutoff: float) -> np.ndarray:
    """Causal One-Euro filter (Casiez et al. 2012) for a quaternion series (F, 4)."""
    out = q.copy()
    dx = 0.0
    for t in range(1, len(q)):
        speed = float(R.angle_between(out[t - 1], q[t])) * fps  # rad/s
        dx = dx + _alpha(d_cutoff, fps) * (speed - dx)
        a = float(_alpha(min_cutoff + beta * abs(dx), fps))
        out[t] = R.slerp(out[t - 1], q[t], a)
    return out


def smooth_rotations(rig: R.Rig) -> R.Rig:
    S = B3.smoothing
    loc = rig.local.copy()
    for j in range(len(rig.names)):
        q = loc[:, j].copy()
        for t in range(1, len(q)):  # keep consecutive quaternions in one hemisphere (q and −q are the same rotation)
            if np.dot(q[t], q[t - 1]) < 0:
                q[t] = -q[t]
        f = one_euro_quat(q, rig.fps, S.min_cutoff_hz, S.beta, S.d_cutoff_hz)
        b = one_euro_quat(q[::-1], rig.fps, S.min_cutoff_hz, S.beta, S.d_cutoff_hz)[::-1]
        loc[:, j] = R.slerp(f, b, 0.5)
    return R.Rig(rig.names, rig.parents, rig.offsets, R.qnorm(loc), rig.trans, rig.fps, rig.source, rig.mesh, dict(rig.meta))


# ───────────────────────────── ground, pitch, foot lock ─────────────────────────────

def transform(rig: R.Rig, rot: np.ndarray, t: np.ndarray) -> R.Rig:
    """Apply a world rotation (quaternion) and translation to the whole body."""
    loc = rig.local.copy()
    root = rig.parents.index(-1)
    loc[:, root] = R.qmul(np.broadcast_to(rot, loc[:, root].shape), loc[:, root])
    trans = R.qrot(np.broadcast_to(rot, rig.trans.shape[:-1] + (4,)), rig.trans) + t
    return R.Rig(rig.names, rig.parents, rig.offsets, loc, trans, rig.fps, rig.source, rig.mesh, dict(rig.meta))


def _foot_heights(rig: R.Rig) -> float:
    """Height of the foot joints above the soles at rest."""
    if rig.mesh is not None:
        v = rig.mesh["vertices"]
        rest = rig.rest_positions()
        return float(min(rest[foot_index(rig, "left"), 1], rest[foot_index(rig, "right"), 1]) - v[:, 1].min())
    return 0.08


def align_ground(rig: R.Rig, events: dict, front: str, back: str, bowling_arm: str) -> R.Rig:
    """Level the ground, run along +z, the front-foot landing at FFC just behind the popping crease.

    The vertical is the estimator's own (camera-level for the lifted skeleton, gravity for GVHMR). Optionally
    (body3d.max_tilt_deg > 0) a tilt along the run is corrected so the back foot at BFC and the front foot at FFC are
    at the same height. Off by default: from one camera, perspective makes the farther foot look higher, and the
    correction then leans the whole body (measured: +6 to +18° of trunk flexion on the side-on clips)."""
    fi, bi = foot_index(rig, front), foot_index(rig, back)
    pos, _ = rig.world()
    d = pos[events["ffc"], fi] - pos[events["bfc"], bi]
    flat = d.copy()
    flat[1] = 0
    if np.linalg.norm(flat) > 1e-6:
        rig = transform(rig, R.swing(flat, np.array([0, 0, 1.0])), np.zeros(3))  # run along +z
        pos, _ = rig.world()
        d = pos[events["ffc"], fi] - pos[events["bfc"], bi]
        tilt = np.arctan2(d[1], d[2])  # front foot higher than the back one: the picture is tilted along the run
        cap = np.radians(float(B3.max_tilt_deg))
        tilt = float(np.clip(tilt, -cap, cap))
        rig = transform(rig, R.from_axis_angle(np.array([tilt, 0, 0])), np.zeros(3))
    pos, _ = rig.world()
    land = pos[events["ffc"], fi]
    # Over the wicket (the usual action): the bowling arm passes next to the stumps, so the bowler lands on the side
    # AWAY from the bowling arm. Facing +z with y up the bowler's right is −x, so a right-armer lands at +x (left of
    # the stumps) and a left-armer at −x. Approximate (the clip doesn't show the crease); the viewer has an
    # over/round switch that moves the stumps to the other side.
    lateral = 0.35 if bowling_arm == "right" else -0.35
    target = np.array([lateral, _foot_heights(rig), -0.10])  # 10 cm behind the popping crease (z = 0), sole on y = 0
    return transform(rig, np.array([0, 0, 0, 1.0]), target - land)


def lock_feet(rig: R.Rig, events: dict, front: str, back: str, n_window: int) -> tuple[R.Rig, dict]:
    """Shift the root so each planted foot stays where it landed (no skating). Returns (rig, contacts)."""
    FL = B3.foot_lock
    pos, _ = rig.world()
    fi, bi = foot_index(rig, front), foot_index(rig, back)
    rel_end = min(n_window - 1, events["release"] + int(round(FL.front_after_release_s * rig.fps)))
    contacts = {"back": [int(events["bfc"]), int(events["ffc"]) - 1], "front": [int(events["ffc"]), int(rel_end)]}
    corr = np.zeros((rig.n, 3))
    held = np.zeros(3)
    spans = sorted([(contacts["back"], bi), (contacts["front"], fi)])
    f = 0
    for (a, b), j in spans:
        a, b = max(0, a), min(rig.n - 1, b)
        corr[f:a] = held
        anchor = pos[a, j] + held
        for t in range(a, b + 1):
            corr[t] = anchor - pos[t, j]
        held = corr[b].copy()
        f = b + 1
    corr[f:] = held
    # no smoothing on the correction: it is already continuous where each lock starts and ends (the held shift),
    # and smoothing would let the planted foot slide again
    trans = rig.trans + corr
    return R.Rig(rig.names, rig.parents, rig.offsets, rig.local, trans, rig.fps, rig.source, rig.mesh, dict(rig.meta)), contacts


def keep_above_ground(rig: R.Rig) -> R.Rig:
    """Lift the body on frames where a foot would be below the ground (estimated depth can swing a foot under it).
    Planted feet are at sole height already, so the foot locks are unaffected."""
    pos, _ = rig.world()
    feet = np.stack([pos[:, foot_index(rig, s), 1] for s in ("left", "right")], 1)
    lift = np.maximum(0.0, _foot_heights(rig) - np.nanmin(feet, axis=1))
    trans = rig.trans.copy()
    trans[:, 1] += np.nan_to_num(lift)
    return R.Rig(rig.names, rig.parents, rig.offsets, rig.local, trans, rig.fps, rig.source, rig.mesh, dict(rig.meta))
