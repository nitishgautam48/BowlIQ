"""Two-camera "Measured 3D": when a delivery has a side-on AND a front-on (or behind) clip.

1. SYNC        the existing audio cross-correlation (a clap / the ball), then refine_offset(): the body-motion signals
               of both clips matched around the audio offset at 1 ms steps (sub-frame), because triangulation needs
               the two views at the same instant.
2. CALIBRATE   per camera intrinsics + pose in the PITCH frame (metres; x = the bowler's left, y up, z down the pitch
               from the bowler's popping crease):
               • pitch markings (calibrate_from_points): ≥ 6 landmarks of PITCH_LANDMARKS clicked in each view, at
                 least one off the ground (a stump top) — camera fitted by OpenCV with square pixels and no
                 distortion; or
               • checkerboard (calibrate_checkerboard + board_pose): intrinsics from a board clip per camera, the
                 poses from one synced frame where both cameras see the board lying on the pitch.
3. TRIANGULATE Pose2Sim's confidence-weighted DLT (Pose2Sim.common.weighted_triangulation; the same maths built in
               when Pose2Sim isn't installed), points seen with low confidence in a view dropped, reprojection error
               reported.
4. IK          OpenSim inverse kinematics through Pose2Sim (scaled Pose2Sim model, COCO-17 marker set): joint angles
               that respect the model's joint constraints (optional: pip install -r requirements-twocam.txt).
The result is a body labelled "Measured 3D" (higher confidence than single-camera estimates).
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.pipeline.body3d.estimators import H36M, H36M_PARENTS, Body3DRaw, rig_from_positions
from app.pipeline.body3d.postprocess import PITCH

log = logging.getLogger("bowliq.twocam")
MIN_CONF = 0.3

_h = PITCH["stump_height"]
_w = PITCH["wicket_width"] / 2
_rc = PITCH["return_crease_half"]
_b = -PITCH["popping_to_stumps"]  # bowling-end stumps (z), popping crease at z = 0
_s = PITCH["stumps_apart"] + _b  # striker's stumps
PITCH_LANDMARKS: dict[str, tuple[float, float, float]] = {
    # bowling end (as the bowler runs in: left = +x)
    "bowl_stumps_left_base": (_w, 0, _b), "bowl_stumps_middle_base": (0, 0, _b), "bowl_stumps_right_base": (-_w, 0, _b),
    "bowl_stumps_left_top": (_w, _h, _b), "bowl_stumps_middle_top": (0, _h, _b), "bowl_stumps_right_top": (-_w, _h, _b),
    "bowl_popping_left": (_rc, 0, 0.0), "bowl_popping_right": (-_rc, 0, 0.0),
    "bowl_return_left_back": (_rc, 0, _b), "bowl_return_right_back": (-_rc, 0, _b),
    # striker's end
    "bat_stumps_left_base": (_w, 0, _s), "bat_stumps_middle_base": (0, 0, _s), "bat_stumps_right_base": (-_w, 0, _s),
    "bat_stumps_left_top": (_w, _h, _s), "bat_stumps_middle_top": (0, _h, _s), "bat_stumps_right_top": (-_w, _h, _s),
    "bat_popping_left": (_rc, 0, _s - PITCH["popping_to_stumps"]),
    "bat_popping_right": (-_rc, 0, _s - PITCH["popping_to_stumps"]),
}


# ───────────────────────────── sync refinement ─────────────────────────────

def refine_offset(corr: Callable[[float], Optional[float]], coarse: float, window_s: float = 0.1,
                  step_s: float = 0.001) -> tuple[float, Optional[float]]:
    """Best offset within coarse ± window_s by the body-motion correlation (sync.motion_matcher), at step_s steps.
    Returns (offset, correlation) — the coarse offset when nothing correlates."""
    best, bc = coarse, None
    for off in np.arange(coarse - window_s, coarse + window_s + 1e-12, step_s):
        c = corr(float(off))
        if c is not None and np.isfinite(c) and (bc is None or c > bc):
            best, bc = float(off), float(c)
    return best, bc


# ───────────────────────────── calibration ─────────────────────────────

def _cam(K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, size: tuple[int, int], err: float, method: str,
         dist: Optional[np.ndarray] = None) -> dict:
    import cv2
    Rm = cv2.Rodrigues(np.asarray(rvec, float))[0]
    return {"K": K.tolist(), "dist": (np.zeros(5) if dist is None else np.ravel(dist)).tolist(), "R": Rm.tolist(),
            "t": np.ravel(tvec).tolist(), "size": list(size), "reprojection_px": round(float(err), 2), "method": method}


def calibrate_from_points(points: dict[str, list[float]], size: tuple[int, int]) -> dict:
    """Camera from clicked pitch landmarks {name: [x_px, y_px]} (≥ 6, at least one stump top)."""
    import cv2
    names = [n for n in points if n in PITCH_LANDMARKS]
    if len(names) < 6:
        raise ValueError("Mark at least 6 pitch landmarks in each view (stump bases and tops, crease corners).")
    W = np.array([PITCH_LANDMARKS[n] for n in names], np.float32)
    if np.ptp(W[:, 1]) < 0.1:
        raise ValueError("Include at least one stump top: points all on the ground can't fix the camera's focal length.")
    img = np.array([points[n] for n in names], np.float32)
    w, h = size
    f0 = 1.2 * max(w, h)
    K0 = np.array([[f0, 0, w / 2], [0, f0, h / 2], [0, 0, 1]], float)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    err, K, _dist, rv, tv = cv2.calibrateCamera([W], [img], (w, h), K0, np.zeros(5), flags=flags)
    return _cam(K, rv[0], tv[0], size, err, "pitch markings")


def calibrate_checkerboard(frames: list[np.ndarray], pattern: tuple[int, int], square_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Intrinsics (K, distortion, RMS px) from frames of a checkerboard clip (pattern = inner corners cols × rows)."""
    import cv2
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    objs, imgs, size = [], [], None
    for fr in frames:
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
        size = g.shape[::-1]
        ok, c = cv2.findChessboardCorners(g, pattern)
        if ok:
            c = cv2.cornerSubPix(g, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3))
            objs.append(obj)
            imgs.append(c)
    if len(objs) < 5:
        raise ValueError(f"The checkerboard was found in only {len(objs)} frames (need 5+): fill the frame with it "
                         "at different angles.")
    err, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None)
    return K, dist, float(err)


def board_pose(frame: np.ndarray, K: np.ndarray, dist: np.ndarray, pattern: tuple[int, int], square_m: float,
               size: tuple[int, int]) -> dict:
    """Camera pose from one frame with the board lying on the pitch: world = the board's frame turned y-up (board x
    → world x, board y → world z), so the ground is y = 0."""
    import cv2
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    ok, c = cv2.findChessboardCorners(g, pattern)
    if not ok:
        raise ValueError("The checkerboard isn't visible in the extrinsics frame.")
    obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    grid = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square_m
    obj[:, 0], obj[:, 2] = grid[:, 0], grid[:, 1]
    ok, rv, tv = cv2.solvePnP(obj, c, K, dist)
    proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - c.reshape(-1, 2)) ** 2, 1))))
    return _cam(K, rv, tv, size, err, "checkerboard", dist)


def projection(cam: dict) -> np.ndarray:
    K, Rm, t = np.array(cam["K"]), np.array(cam["R"]), np.array(cam["t"]).reshape(3, 1)
    return K @ np.hstack([Rm, t])


def undistort(cam: dict, pts: np.ndarray) -> np.ndarray:
    d = np.array(cam.get("dist") or np.zeros(5))
    if not np.any(d):
        return pts
    import cv2
    K = np.array(cam["K"])
    flat = pts.reshape(-1, 1, 2).astype(np.float64)
    return cv2.undistortPoints(flat, K, d, P=K).reshape(pts.shape)


# ───────────────────────────── triangulation ─────────────────────────────

def _weighted_dlt(P_all, x_all, y_all, w_all) -> np.ndarray:
    A = []
    for P_, x, y, w in zip(P_all, x_all, y_all, w_all, strict=True):
        A += [(P_[0] - x * P_[2]) * w, (P_[1] - y * P_[2]) * w]
    if len(A) < 4:
        return np.array([np.nan, np.nan, np.nan, 1.0])
    _, _, vt = np.linalg.svd(np.array(A))
    v = vt[-1]
    return np.array([v[0] / v[3], v[1] / v[3], v[2] / v[3], 1.0])


def triangulate(cams: list[dict], kps: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, str]:
    """kps: per camera (F, J, 3) pixels + confidence → (points (F, J, 3) metres, reprojection error (F, J) px, engine)."""
    try:
        from Pose2Sim.common import weighted_triangulation as tri
        engine = "Pose2Sim"
    except Exception:  # Pose2Sim not installed: the same confidence-weighted DLT
        tri, engine = _weighted_dlt, "built-in DLT (Pose2Sim not installed)"
    Ps = [projection(c) for c in cams]
    kps = [np.concatenate([undistort(c, k[..., :2]), k[..., 2:3]], -1) for c, k in zip(cams, kps, strict=True)]
    F, Jn = kps[0].shape[:2]
    out = np.full((F, Jn, 3), np.nan)
    err = np.full((F, Jn), np.nan)
    for f in range(F):
        for j in range(Jn):
            use = [c for c in range(len(cams)) if kps[c][f, j, 2] >= MIN_CONF and np.isfinite(kps[c][f, j, :2]).all()]
            if len(use) < 2:
                continue
            Q = np.asarray(tri([Ps[c] for c in use], [kps[c][f, j, 0] for c in use], [kps[c][f, j, 1] for c in use],
                               [kps[c][f, j, 2] for c in use]), float)
            if not np.isfinite(Q).all():
                continue
            out[f, j] = Q[:3]
            e = []
            for c in use:
                p = Ps[c] @ Q
                e.append(np.hypot(p[0] / p[2] - kps[c][f, j, 0], p[1] / p[2] - kps[c][f, j, 1]))
            err[f, j] = float(np.mean(e))
    return out, err, engine


# ───────────────────────────── COCO-17 → H36M, measured body ─────────────────────────────

COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
        "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
        "right_ankle"]


def coco_to_h36m(X: np.ndarray) -> np.ndarray:
    c = {n: X[:, i] for i, n in enumerate(COCO)}
    pel = 0.5 * (c["left_hip"] + c["right_hip"])
    tho = 0.5 * (c["left_shoulder"] + c["right_shoulder"])
    rows = {"pelvis": pel, "r_hip": c["right_hip"], "r_knee": c["right_knee"], "r_ankle": c["right_ankle"],
            "l_hip": c["left_hip"], "l_knee": c["left_knee"], "l_ankle": c["left_ankle"], "spine": 0.5 * (pel + tho),
            "thorax": tho, "nose": c["nose"], "head": c["nose"] + 0.5 * (c["nose"] - tho),
            "l_shoulder": c["left_shoulder"], "l_elbow": c["left_elbow"], "l_wrist": c["left_wrist"],
            "r_shoulder": c["right_shoulder"], "r_elbow": c["right_elbow"], "r_wrist": c["right_wrist"]}
    return np.stack([rows[n] for n in H36M], 1)


def front_at_side_frames(front_img: np.ndarray, front_vis: np.ndarray, front_fps: float, side_frames: np.ndarray,
                         side_fps: float, offset_s: float) -> np.ndarray:
    """The front clip's keypoints (F, J, 3) at the side clip's frame times (front_t = side_t + offset), interpolated."""
    t = side_frames / side_fps + offset_s
    ft = np.arange(len(front_img)) / front_fps
    out = np.full((len(t), front_img.shape[1], 3), np.nan)
    for j in range(front_img.shape[1]):
        for d in range(2):
            ok = np.isfinite(front_img[:, j, d])
            if ok.sum() >= 2:
                out[:, j, d] = np.interp(t, ft[ok], front_img[ok, j, d], left=np.nan, right=np.nan)
        out[:, j, 2] = np.interp(t, ft, np.nan_to_num(front_vis[:, j]), left=0, right=0)
    return out


def measured_body(side_img: np.ndarray, side_vis: np.ndarray, front_img: np.ndarray, front_vis: np.ndarray,
                  side_fps: float, front_fps: float, offset_s: float, calib: dict, window: tuple[int, int]) -> Body3DRaw:
    """Triangulated body for the side clip's frames in window (side clip keypoints (F, J, 2) image px)."""
    a, b = window
    fr = np.arange(a, b + 1)
    ks = np.concatenate([side_img[a:b + 1, :17], np.nan_to_num(side_vis[a:b + 1, :17, None])], -1)
    kf = front_at_side_frames(front_img[:, :17], front_vis[:, :17], front_fps, fr, side_fps, offset_s)
    cams = [calib["cameras"]["side"], calib["cameras"]["front"]]
    X, err, engine = triangulate(cams, [ks, kf])
    H = coco_to_h36m(X)
    rig = rig_from_positions(H, H36M, H36M_PARENTS, side_fps, "measured")
    Rs, ts = np.array(cams[0]["R"]), np.array(cams[0]["t"])
    cam = H @ Rs.T + ts  # side camera frame (OpenCV: x right, y down, z away) for the view-plane checks
    rig.meta.update({"reprojection_px": float(np.nanmedian(err)) if np.isfinite(err).any() else None,
                     "triangulation": engine, "coco_world": X})
    return Body3DRaw(rig=rig, cam_joints=cam, kind="measured", label="Measured 3D")


# ───────────────────────────── OpenSim IK (via Pose2Sim) ─────────────────────────────

TRC_MARKERS = {"Nose": "nose", "LShoulder": "left_shoulder", "RShoulder": "right_shoulder", "LElbow": "left_elbow",
               "RElbow": "right_elbow", "LWrist": "left_wrist", "RWrist": "right_wrist", "LHip": "left_hip",
               "RHip": "right_hip", "LKnee": "left_knee", "RKnee": "right_knee", "LAnkle": "left_ankle",
               "RAnkle": "right_ankle"}


def write_trc(path: Path, X: np.ndarray, fps: float) -> None:
    """COCO-17 world points (F, 17, 3) metres → OpenSim TRC with Pose2Sim's COCO_17 marker names (+ Neck)."""
    # OpenSim convention: X forward (down the pitch = our +z), Y up, Z to the right (= our −x)
    Xo = np.stack([X[..., 2], X[..., 1], -X[..., 0]], -1)
    c = {n: Xo[:, i] for i, n in enumerate(COCO)}
    cols = {k: c[v] for k, v in TRC_MARKERS.items()}
    cols["Neck"] = 0.5 * (c["left_shoulder"] + c["right_shoulder"])
    names = list(cols)
    F = len(X)
    lines = ["PathFileType\t4\t(X/Y/Z)\tdelivery.trc",
             "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
             f"{fps:g}\t{fps:g}\t{F}\t{len(names)}\tm\t{fps:g}\t1\t{F}",
             "Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t",
             "\t\t" + "\t".join(f"X{i + 1}\tY{i + 1}\tZ{i + 1}" for i in range(len(names))), ""]
    for f in range(F):
        vals = []
        for n in names:
            p = cols[n][f]
            vals += ["" if not np.isfinite(v) else f"{v:.5f}" for v in p]
        lines.append(f"{f + 1}\t{f / fps:.5f}\t" + "\t".join(vals))
    path.write_text("\n".join(lines) + "\n")


def opensim_ik(X: np.ndarray, fps: float, height_m: float, mass_kg: float = 75.0) -> Optional[dict]:
    """Scale Pose2Sim's OpenSim model to the markers and run IK. Returns {column: [degrees per frame]} or None when
    OpenSim / Pose2Sim aren't installed (pip install -r requirements-twocam.txt)."""
    try:
        import Pose2Sim
        from Pose2Sim.kinematics import perform_IK, perform_scaling
    except Exception:
        return None
    import opensim
    import pandas as pd
    setup = Path(Pose2Sim.__file__).parent / "OpenSim_Setup"
    with tempfile.TemporaryDirectory(prefix="bowliq_ik_") as tmp:
        d = Path(tmp)
        trc = d / "delivery.trc"
        write_trc(trc, X, fps)
        logs = d / "opensim_logs.txt"  # Pose2Sim reads OpenSim's log for its IK error summary
        opensim.Logger.removeFileSink()
        opensim.Logger.addFileSink(str(logs))
        try:
            perform_scaling(trc, "COCO_17", d, setup, subject_height=height_m, subject_mass=mass_kg)
            perform_IK(trc, d, setup, "COCO_17")
        finally:
            opensim.Logger.removeFileSink()
        mot = d / "delivery.mot"
        if not mot.exists():
            return None
        txt = mot.read_text().splitlines()
        start = next(i for i, ln in enumerate(txt) if ln.strip().lower() == "endheader") + 1
        df = pd.read_csv(mot, sep="\t", skiprows=start)
    return {c.strip(): df[c].astype(float).round(2).tolist() for c in df.columns}
