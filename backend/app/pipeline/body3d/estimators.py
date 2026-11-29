"""Body3DEstimator interface and implementations (config/pipeline.yaml → body3d.estimator):

  gvhmr    GVHMR (Shen et al., SIGGRAPH Asia 2024): SMPL-X pose + shape per frame, gravity-aligned global
           trajectory, from the bowler's bounding boxes and 2D keypoints. Runs in GVHMR's own Python environment
           (subprocess); needs the GVHMR repo + checkpoints and the SMPL-X model file (README → 3D body).
  lifted   the 2D-anchored MotionBERT skeleton BowlIQ already computes, rigged so it can drive a body mesh.
           Always available with PyTorch; the fallback when GVHMR or the body model files are missing.
  auto     gvhmr when installed and its files are present, else lifted.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

from app.core.errors import BowlIQError
from app.pipeline.body3d import rig as R
from app.pipeline.body3d.body_model import BODY22, SMPL_NAMES, SMPL_PARENTS, BodyModel, model_path
from app.pipeline.params import P

log = logging.getLogger("bowliq.body3d")
B3 = P.body3d
H36M = ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine", "thorax", "nose", "head",
        "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"]
H36M_PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]


@dataclass
class Body3DInputs:
    video: Path  # the processed side-on clip
    fps: float
    window: tuple[int, int]  # analysed frames [a, b]
    width: int
    height: int
    bbox: np.ndarray  # (L, 4) bowler box per window frame, pixels x0 y0 x1 y1
    kp2d: np.ndarray  # (L, 17, 3) COCO-17 image coords + confidence
    lifted_xyz: Optional[np.ndarray] = None  # (L, 17, 3) H36M camera coords (x right, y down, z away), anchored
    height_m: Optional[float] = None


@dataclass
class Body3DRaw:
    rig: R.Rig  # world frame (y up), units as produced (scaled later)
    cam_joints: Optional[np.ndarray]  # (L, J, 3) the same joints in camera coords (x right, y down, z away)
    kind: str  # "smplx" | "lifted"
    betas: Optional[np.ndarray] = None
    model: Optional[BodyModel] = None
    label: str = ""


class Body3DEstimator(Protocol):
    name: str

    def available(self) -> tuple[bool, str]: ...

    def estimate(self, inp: Body3DInputs) -> Body3DRaw: ...


# ───────────────────────────── lifted (MotionBERT skeleton) ─────────────────────────────

REST_DIR = {  # rest directions of each joint from its parent (bowler facing +z, left = +x, up = +y)
    "r_hip": (-1, 0, 0), "r_knee": (0, -1, 0), "r_ankle": (0, -1, 0), "l_hip": (1, 0, 0), "l_knee": (0, -1, 0),
    "l_ankle": (0, -1, 0), "spine": (0, 1, 0), "thorax": (0, 1, 0), "nose": (0, 0.6, 0.8), "head": (0, 0.8, -0.6),
    "l_shoulder": (1, 0, 0), "l_elbow": (1, 0, 0), "l_wrist": (1, 0, 0), "r_shoulder": (-1, 0, 0),
    "r_elbow": (-1, 0, 0), "r_wrist": (-1, 0, 0)}


def _frame(x_axis: np.ndarray, y_axis: np.ndarray) -> np.ndarray:
    """Rotation matrices (F, 3, 3) whose columns are an orthonormal frame from an approximate x and y axis."""
    y = y_axis / np.maximum(np.linalg.norm(y_axis, axis=-1, keepdims=True), 1e-9)
    z = np.cross(x_axis, y)
    z /= np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), 1e-9)
    x = np.cross(y, z)
    return np.stack([x, y, z], -1)


def rig_from_positions(P3: np.ndarray, names: list[str], parents: list[int], fps: float, source: str) -> R.Rig:
    """Rig whose FK reproduces the bone directions of world positions P3 (F, J, 3) with one length per bone (the
    median): pelvis and thorax get full frames (hip line / shoulder line + spine), other joints the minimal swing
    from their parent's frame, so twist isn't invented."""
    F, Jn = P3.shape[:2]
    idx = {n: i for i, n in enumerate(names)}
    lengths = np.array([np.nanmedian(np.linalg.norm(P3[:, j] - P3[:, p], axis=-1)) if p >= 0 else 0.0
                        for j, p in enumerate(parents)])
    offsets = np.zeros((Jn, 3))
    for j, n in enumerate(names):
        if parents[j] >= 0:
            d = np.asarray(REST_DIR[n], float)
            offsets[j] = d / np.linalg.norm(d) * lengths[j]
    world = np.zeros((F, Jn, 4))
    pel, th = idx["pelvis"], idx["thorax"]
    world[:, pel] = R.from_matrix(_frame(P3[:, idx["l_hip"]] - P3[:, idx["r_hip"]], P3[:, idx["spine"]] - P3[:, pel]))
    for j, p in enumerate(parents):
        if p < 0:
            continue
        kids = [c for c, q in enumerate(parents) if q == j]
        if j == th:
            world[:, j] = R.from_matrix(_frame(P3[:, idx["l_shoulder"]] - P3[:, idx["r_shoulder"]],
                                               P3[:, idx["nose"]] - P3[:, j]))
            rest = R.from_matrix(_frame(np.array([1.0, 0, 0]), np.asarray(REST_DIR["nose"], float))[None])[0]
            world[:, j] = R.qmul(world[:, j], R.qconj(rest))  # the thorax frame at rest is the identity
        elif len(kids) == 1:
            c = kids[0]
            cur = R.qrot(world[:, p], np.broadcast_to(offsets[c], (F, 3)))
            world[:, j] = R.qmul(R.swing(cur, P3[:, c] - P3[:, j]), world[:, p])
        else:
            world[:, j] = world[:, p]
    local = np.zeros_like(world)
    for j, p in enumerate(parents):
        local[:, j] = world[:, j] if p < 0 else R.qmul(R.qconj(world[:, p]), world[:, j])
    return R.Rig(names=list(names), parents=list(parents), offsets=offsets, local=R.qnorm(local),
                 trans=P3[:, pel].copy(), fps=fps, source=source)


class LiftedEstimator:
    name = "lifted"

    def available(self) -> tuple[bool, str]:
        return True, ""

    def estimate(self, inp: Body3DInputs) -> Body3DRaw:
        if inp.lifted_xyz is None or not np.isfinite(inp.lifted_xyz).any():
            raise BowlIQError("NO_3D", "There's no 3D pose to build the body from.", "Install PyTorch for 3D.", 500)
        cam = inp.lifted_xyz.copy()
        # the anchored skeleton is pelvis-relative, in image pixels: put it back on the pelvis's image trajectory
        # (mid-hip, COCO 11/12) so the body travels; depth stays relative (orthographic camera)
        hips = inp.kp2d[:, [11, 12], :2]
        okh = (inp.kp2d[:, [11, 12], 2] > 0).all(1)
        pel = np.where(okh[:, None], hips.mean(1), np.nan)
        t = np.arange(len(pel))
        for k in range(2):
            good = np.isfinite(pel[:, k])
            if good.sum() >= 2:
                pel[:, k] = np.interp(t, t[good], pel[good, k])
        cam[..., :2] += np.nan_to_num(pel)[:, None, :]
        world = cam * np.array([1.0, -1.0, -1.0])  # camera (y down, z away) → y up, z toward the camera
        rig = rig_from_positions(world, H36M, H36M_PARENTS, inp.fps, "lifted")
        return Body3DRaw(rig=rig, cam_joints=cam, kind="lifted", label="3D from the 2D-anchored skeleton")


# ───────────────────────────── GVHMR (SMPL-X) ─────────────────────────────

def _gvhmr_paths() -> tuple[Path, str]:
    repo = Path(os.path.expandvars(str(B3.gvhmr.repo_dir))).expanduser()
    py = os.path.expandvars(str(B3.gvhmr.python))
    return repo, py


class GVHMREstimator:
    name = "gvhmr"

    def available(self) -> tuple[bool, str]:
        repo, py = _gvhmr_paths()
        missing = []
        if not (repo / "tools" / "demo" / "demo.py").exists():
            missing.append(f"the GVHMR code at {repo} (body3d.gvhmr.repo_dir)")
        if not (shutil.which(py) or Path(py).exists()):
            missing.append(f"GVHMR's Python ({py}, body3d.gvhmr.python)")
        ck = repo / "inputs" / "checkpoints"
        if repo.exists():
            missing.extend(str(ck / f) for f in ("gvhmr/gvhmr_siga24_release.ckpt", "hmr2/epoch=10-step=25000.ckpt",
                                                 "body_models/smplx/SMPLX_NEUTRAL.npz") if not (ck / f).exists())
        if not model_path("smplx").exists():
            missing.append(str(model_path("smplx")))
        return (not missing), ("Missing: " + "; ".join(missing)) if missing else ""

    def _run(self, inp: Body3DInputs, work: Path) -> Path:
        import cv2
        repo, py = _gvhmr_paths()
        a, b = inp.window
        clip = work / "window.mp4"
        cap = cv2.VideoCapture(str(inp.video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        wr = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), inp.fps, (inp.width, inp.height))
        for _ in range(a, b + 1):
            ok, fr = cap.read()
            if not ok:
                break
            wr.write(fr)
        wr.release()
        cap.release()
        np.savez(work / "inputs.npz", bbx_xyxy=inp.bbox.astype(np.float32), kp2d=inp.kp2d.astype(np.float32))
        cmd = [py, str(Path(__file__).with_name("gvhmr_runner.py")), "--video", str(clip), "--inputs",
               str(work / "inputs.npz"), "--output_root", str(work / "out")]
        if B3.gvhmr.static_cam:
            cmd.append("--static_cam")
        if B3.gvhmr.f_mm:
            cmd += ["--f_mm", str(int(B3.gvhmr.f_mm))]
        out = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=int(B3.gvhmr.timeout_s), check=False)  # nosec B603 (fixed argv, no shell)
        if out.returncode != 0:
            log.error("GVHMR failed: %s", out.stderr[-2000:])
            raise BowlIQError("GVHMR_FAILED", "GVHMR couldn't reconstruct the body for this delivery.",
                              "Check the backend log; the skeleton-based 3D body is used meanwhile.", 500)
        res = work / "out" / "window" / "hmr4d_results.pt"
        if not res.exists():
            raise BowlIQError("GVHMR_FAILED", "GVHMR finished without results.", "Check the backend log.", 500)
        return res

    def estimate(self, inp: Body3DInputs) -> Body3DRaw:
        ok, why = self.available()
        if not ok:
            raise BowlIQError("GVHMR_MISSING", "GVHMR isn't set up.", why + " — see README → '3D body'.", 500)
        model = BodyModel.load("smplx")
        import torch
        with tempfile.TemporaryDirectory(prefix="bowliq_gvhmr_") as tmp:
            pred = torch.load(self._run(inp, Path(tmp)), map_location="cpu", weights_only=True)
        return rig_from_smpl_params(model, {k: v.numpy() for k, v in pred["smpl_params_global"].items()},
                                    {k: v.numpy() for k, v in pred["smpl_params_incam"].items()}, inp.fps, "gvhmr")


def rig_from_smpl_params(model: BodyModel, glob: dict, incam: Optional[dict], fps: float, source: str) -> Body3DRaw:
    """SMPL(-X) parameters → rig (constant shape: the median betas), mesh and camera-frame joints."""
    betas = np.median(np.asarray(glob["betas"], float).reshape(len(glob["betas"]), -1), axis=0)
    v, jr = model.shaped(betas)
    nj = model.n_joints
    parents = SMPL_PARENTS[:nj]
    offsets = np.array([jr[j] - (jr[p] if p >= 0 else 0) for j, p in enumerate(parents)])

    def local_of(params: dict) -> tuple[np.ndarray, np.ndarray]:
        go = np.asarray(params["global_orient"], float).reshape(-1, 3)
        bp = np.asarray(params["body_pose"], float).reshape(len(go), -1, 3)[:, :nj - 1]
        aa = np.concatenate([go[:, None], bp], 1)
        if aa.shape[1] < nj:
            aa = np.concatenate([aa, np.zeros((len(aa), nj - aa.shape[1], 3))], 1)
        return R.from_axis_angle(aa), np.asarray(params["transl"], float).reshape(-1, 3) + jr[0]

    loc, tr = local_of(glob)
    jidx, wts = model.skin_top4()
    rig = R.Rig(names=SMPL_NAMES[:nj], parents=parents, offsets=offsets, local=loc, trans=tr, fps=fps, source=source,
                mesh={"vertices": v, "faces": model.faces, "joints": jidx, "weights": wts})
    cam = None
    if incam is not None:
        cl, ct = local_of(incam)
        cam = R.Rig(rig.names, parents, offsets, cl, ct, fps).world()[0]  # OpenCV camera frame: x right, y down
    return Body3DRaw(rig=rig, cam_joints=cam, kind=model.kind, betas=betas, model=model,
                     label="3D body model (GVHMR, SMPL-X)")


def get_estimator() -> tuple[Body3DEstimator, list[str]]:
    """The configured estimator (falls back to lifted, with the reason, when GVHMR isn't usable)."""
    want = str(B3.estimator)
    notes: list[str] = []
    if want in ("gvhmr", "auto"):
        g = GVHMREstimator()
        ok, why = g.available()
        if ok:
            return g, notes
        if want == "gvhmr":
            notes.append(f"GVHMR was selected but isn't usable. {why} — see README → '3D body'. Using the "
                         "skeleton-based 3D body.")
    return LiftedEstimator(), notes


__all__ = ["BODY22", "Body3DEstimator", "Body3DInputs", "Body3DRaw", "GVHMREstimator", "LiftedEstimator",
           "get_estimator", "rig_from_positions", "rig_from_smpl_params"]
