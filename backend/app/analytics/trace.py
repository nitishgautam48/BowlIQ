"""DeliveryTrace: the compact per-delivery record the analytics modules read (storage/analyses/{id}/trace.npz).

Written at the end of every analysis (orchestrator.analyse), so a session's deliveries can be analysed together
without re-running pose or reading videos.

  xy      (F, J, 2) smoothed keypoints in the analysis frame: pixels, bowling direction = +x, y UP
  vis     (F, J) visibility 0-1, valid (F, J) measured or short-gap interpolated
  xyz     (F, 17, 3) 3D pose (Human3.6M joints, camera coords x right / y DOWN / z away, pelvis origin, pixels after
          2D anchoring) or None without PyTorch
  events  {"bfc", "ffc", "release"} frame numbers
  scale   body_height_px; metres_per_pixel when the bowler's height is known (else velocities stay in body heights)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from app.pipeline.types import J

H36M = ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine", "thorax", "nose", "head",
        "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"]
HJ = {n: i for i, n in enumerate(H36M)}
TRACE_FILE = "trace.npz"


@dataclass
class DeliveryTrace:
    fps: float
    xy: np.ndarray
    vis: np.ndarray
    valid: np.ndarray
    events: dict
    body_height_px: float
    bowling_arm: str = "right"
    front_leg: str = "left"
    back_leg: str = "right"
    view: str = "side-on"
    metres_per_pixel: Optional[float] = None
    xyz: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.xy.shape[0])

    def joint(self, name: str) -> np.ndarray:
        return self.xy[:, J[name], :]

    def j3(self, name: str) -> Optional[np.ndarray]:
        """(F, 3) 3D joint in a y-UP frame (x right, y up, z toward the camera), or None without 3D."""
        if self.xyz is None:
            return None
        p = self.xyz[:, HJ[name], :].copy()
        p[:, 1] *= -1
        p[:, 2] *= -1
        return p

    @property
    def has_3d(self) -> bool:
        return bool(self.xyz is not None and np.isfinite(self.xyz).any())

    def to_metres(self, px: np.ndarray | float) -> np.ndarray | float:
        """Pixels → metres when the height is known, else → body heights (unit given by self.length_unit)."""
        return px * self.metres_per_pixel if self.metres_per_pixel else px / self.body_height_px

    @property
    def length_unit(self) -> str:
        return "m" if self.metres_per_pixel else "BH"


def save_trace(path: Path, kin, events, scale, view: str, xyz: Optional[np.ndarray]) -> None:
    roles = kin.roles or {}
    meta = {"fps": float(kin.fps), "events": {"bfc": int(events.bfc.frame), "ffc": int(events.ffc.frame),
                                              "release": int(events.release.frame)},
            "body_height_px": float(scale.body_height_px), "metres_per_pixel": scale.metres_per_pixel,
            "bowling_arm": kin.bowling_arm, "front_leg": roles.get("front_leg") or ("left" if kin.bowling_arm == "right" else "right"),
            "back_leg": roles.get("back_leg") or kin.bowling_arm, "view": view}
    arrays = {"xy": kin.xy.astype(np.float32), "vis": kin.vis.astype(np.float32), "valid": kin.valid}
    if xyz is not None:
        arrays["xyz"] = xyz.astype(np.float32)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
    tmp.replace(path)


def load_trace(path: Path) -> Optional[DeliveryTrace]:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        xyz = z["xyz"].astype(float) if "xyz" in z.files else None
        return DeliveryTrace(fps=meta["fps"], xy=z["xy"].astype(float), vis=z["vis"].astype(float),
                             valid=z["valid"].astype(bool), events=meta["events"], body_height_px=meta["body_height_px"],
                             bowling_arm=meta["bowling_arm"], front_leg=meta["front_leg"], back_leg=meta["back_leg"],
                             view=meta["view"], metres_per_pixel=meta.get("metres_per_pixel"), xyz=xyz, meta=meta)
