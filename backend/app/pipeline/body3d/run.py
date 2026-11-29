"""The 3D body stage of an analysis: build inputs from the 2D track, estimate, post-process, export, measure."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.errors import BowlIQError
from app.pipeline.body3d import mannequin, metrics3d, postprocess
from app.pipeline.body3d.estimators import Body3DInputs, Body3DRaw, LiftedEstimator, get_estimator
from app.pipeline.body3d.export import write_glb
from app.pipeline.params import P

log = logging.getLogger("bowliq.body3d")
B3 = P.body3d
GLB, JSON = "body3d.glb", "body3d.json"


@dataclass
class Body3DResult:
    kind: str  # "smplx" | "lifted" | "measured"
    label: str
    measured: bool
    window: tuple[int, int]
    cam_xyz: Optional[np.ndarray]  # (n, 17, 3) H36M camera coords over the whole clip, for lift3d.angles
    covered: Optional[np.ndarray]
    notes: list[str] = field(default_factory=list)
    files: dict = field(default_factory=dict)


def window(kin, events) -> tuple[int, int]:
    fps = kin.fps
    a = int(max(0, events.bfc.frame - (1.0 + B3.pad_s) * fps))
    b = int(min(kin.n - 1, events.release.frame + (0.5 + B3.pad_s) * fps))
    return a, b


def inputs(kin, events, video: Path, lifted_xyz: Optional[np.ndarray], height_m: Optional[float]) -> Body3DInputs:
    a, b = window(kin, events)
    img = kin.img_xy[a:b + 1]
    vis = np.where(kin.valid[a:b + 1], np.clip(kin.vis[a:b + 1], 0, 1), 0.0)
    box = np.full((b - a + 1, 4), np.nan)
    for i in range(len(img)):
        ok = np.isfinite(img[i]).all(1) & (vis[i] > 0.2)
        if ok.sum() >= 4:
            lo, hi = img[i][ok].min(0), img[i][ok].max(0)
            pad = 0.1 * (hi - lo)
            box[i] = [*(lo - pad), *(hi + pad)]
    t = np.arange(len(box))
    for k in range(4):  # frames without enough keypoints: interpolate the box
        okk = np.isfinite(box[:, k])
        if okk.sum() >= 2:
            box[:, k] = np.interp(t, t[okk], box[okk, k])
    kp = np.concatenate([np.nan_to_num(img[:, :17]), vis[:, :17, None]], -1)
    lx = None if lifted_xyz is None else lifted_xyz[a:b + 1]
    return Body3DInputs(video=video, fps=kin.fps, window=(a, b), width=kin.width, height=kin.height,
                        bbox=np.nan_to_num(box), kp2d=kp, lifted_xyz=lx, height_m=height_m)


def crop_valid(raw: Body3DRaw, a: int, events) -> tuple[Body3DRaw, int]:
    """Keep the frames where the body exists (the estimator may cover less than the window), filling short gaps
    inside by interpolation (slerp for rotations). Needs BFC … release inside."""
    from app.pipeline.body3d import rig as R
    rg = raw.rig
    ok = np.isfinite(rg.local).all((1, 2)) & np.isfinite(rg.trans).all(1)
    if ok.all():
        return raw, a
    idx = np.where(ok)[0]
    if len(idx) < 3 or idx[0] > events.bfc.frame - a or idx[-1] < events.release.frame - a:
        raise BowlIQError("NO_3D", "The 3D body doesn't cover back foot contact to release.",
                          "The bowler needs to be visible through the delivery stride.", 500)
    s, e = int(idx[0]), int(idx[-1])
    loc, tr = rg.local[s:e + 1].copy(), rg.trans[s:e + 1].copy()
    good = ok[s:e + 1]
    gi = np.where(good)[0]
    for t in np.where(~good)[0]:
        lo, hi = gi[gi < t].max(), gi[gi > t].min()
        w = (t - lo) / (hi - lo)
        loc[t] = R.slerp(loc[lo], loc[hi], w)
        tr[t] = (1 - w) * tr[lo] + w * tr[hi]
    rig = R.Rig(rg.names, rg.parents, rg.offsets, loc, tr, rg.fps, rg.source, rg.mesh, dict(rg.meta))
    cam = None if raw.cam_joints is None else raw.cam_joints[s:e + 1]
    return Body3DRaw(rig=rig, cam_joints=cam, kind=raw.kind, betas=raw.betas, model=raw.model, label=raw.label), a + s


MIN_STRIDE_H = 0.35  # a delivery stride under this × height at FFC means the depth along the run wasn't recovered


def reliability(rig, ev: dict, front: str, back: str, height_m: float, camera_view: Optional[str],
                measured: bool) -> tuple[bool, Optional[str], float]:
    """(reliable, reason, stride in body heights). One camera can't see how far the stride reaches along the pitch when
    it looks along the pitch (front-on / from behind): the legs collapse together. Judged from the view and, whatever
    the view label says, from the body itself (a delivery stride is ~0.6–0.9 of height; under 0.35 it wasn't found)."""
    pos, _ = rig.world()
    fi, bi = postprocess.foot_index(rig, front), postprocess.foot_index(rig, back)
    stride = float((pos[ev["ffc"], fi] - pos[ev["ffc"], bi])[2] / max(height_m, 1e-6))
    if measured:
        return True, None, stride
    if camera_view in ("front-on", "behind"):
        where = "from behind the bowler" if camera_view == "behind" else "front-on"
        return False, (f"Filmed {where}: one camera can't see how far the stride reaches along the pitch, so this 3D "
                       "body's stride and side-on angles (knees, trunk) aren't reliable. For the 3D body, film side-on "
                       "(or add a second, side-on clip for Measured 3D)."), stride
    if stride < MIN_STRIDE_H:
        return False, (f"The 3D stride came out at {stride:.2f} × your height (a delivery stride is about 0.6–0.9), "
                       "so the depth along the pitch wasn't recovered from this camera angle. Side-on angles in 3D "
                       "aren't reliable; film more side-on for the 3D body."), stride
    return True, None, stride


def run(files_dir: Path, kin, events, video: Path, lifted_xyz: Optional[np.ndarray], height_m: Optional[float],
        raw_override: Optional[Body3DRaw] = None, camera_view: Optional[str] = None) -> Body3DResult:
    """Estimate, post-process and export the 3D body. raw_override: an already-built body (two-camera Measured 3D)."""
    inp = inputs(kin, events, video, lifted_xyz, height_m)
    a, b = inp.window
    notes: list[str] = []
    if raw_override is not None:
        raw = raw_override
    else:
        est, notes = get_estimator()
        try:
            raw = est.estimate(inp)
        except BowlIQError as exc:
            if est.name == "lifted":
                raise
            notes.append(f"{exc.message} {exc.fix} Using the skeleton-based 3D body.")
            raw = LiftedEstimator().estimate(inp)
    raw, a = crop_valid(raw, a, events)
    rig, place = postprocess.scale_to_height(raw.rig, height_m)
    rig, n_clamped = postprocess.apply_limits(rig)
    rig = postprocess.smooth_rotations(rig)
    roles = kin.roles or {}
    front = roles.get("front_leg") or ("left" if kin.bowling_arm == "right" else "right")
    back = roles.get("back_leg") or kin.bowling_arm
    b = a + rig.n - 1
    ev = {"bfc": events.bfc.frame - a, "ffc": events.ffc.frame - a, "release": events.release.frame - a}
    rig = postprocess.align_ground(rig, ev, front, back, kin.bowling_arm)
    rig, contacts = postprocess.lock_feet(rig, ev, front, back, rig.n)
    rig = postprocess.keep_above_ground(rig)
    if rig.mesh is None:
        rig.mesh = mannequin.build(rig, place.height_m)
    glb = write_glb(files_dir / GLB, rig, float(B3.max_glb_mb))
    reliable, why, stride = reliability(rig, ev, front, back, place.height_m, camera_view, raw.kind == "measured")
    if why:
        notes.append(why)
    pos, ang, cm = metrics3d.series(rig, front, back, kin.bowling_arm)
    data = {
        "version": 1, "source": raw.kind, "label": raw.label, "measured": raw.kind == "measured",
        "fps": rig.fps, "window": [a, b], "frames": rig.n,
        "events": {k: {"frame": int(v), "frame_in_clip": int(v + a), "t": round(v / rig.fps, 4)} for k, v in ev.items()},
        "contacts": contacts, "scale": {"height_m": place.height_m, "height_source": place.height_source,
                                        "factor": round(place.scale, 6)},
        "bowling_arm": kin.bowling_arm, "front_leg": front, "back_leg": back,
        "joints": rig.names, "parents": rig.parents, "positions": metrics3d.rnd_list(pos),
        "angles": {k: metrics3d.rnd_list(v, 1) for k, v in ang.items()},
        "com": metrics3d.rnd_list(cm["com"]), "com_velocity": metrics3d.rnd_list(cm["com_velocity"]),
        "pitch": postprocess.PITCH, "limits_clamped_joint_frames": n_clamped, "glb": glb, "notes": notes,
        "camera_view": camera_view, "reliable": reliable, "stride_height": round(stride, 3),
    }
    (files_dir / JSON).write_text(json.dumps(data, separators=(",", ":"), allow_nan=True).replace("NaN", "null"))
    cam_xyz, cov = (None, None)
    if raw.cam_joints is not None:
        cam_xyz, cov = metrics3d.full_length(raw.cam_joints, raw.rig.names, a, kin.n)
    return Body3DResult(kind=raw.kind, label=raw.label, measured=raw.kind == "measured", window=(a, b),
                        cam_xyz=cam_xyz, covered=cov, notes=notes, files={"glb": GLB, "json": JSON, **glb})
