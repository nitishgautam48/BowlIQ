"""SMPL / SMPL-X body models (your licensed files) and linear blend skinning.

Where the files go (register and download them yourself; they can't be redistributed):

  backend/models/body_models/smplx/SMPLX_NEUTRAL.npz   SMPL-X (needed by GVHMR, which predicts SMPL-X parameters)
  backend/models/body_models/smpl/SMPL_NEUTRAL.pkl     SMPL (optional: WHAM and other SMPL estimators)

  SMPL-X: https://smpl-x.is.tue.mpg.de  → Download → "SMPL-X v1.1 (NPZ+PKL)" → models/smplx/SMPLX_NEUTRAL.npz
  SMPL:   https://smpl.is.tue.mpg.de    → Download → "SMPL for Python" v1.1.0 → SMPL_NEUTRAL.pkl
          (the file inside the zip is basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl: rename it)

Only the body is used: SMPL-X's first 22 joints (pelvis … wrists), hands and face at rest.
"""
from __future__ import annotations

import pickle  # nosec B403 (only the user's own licensed model files, loaded with a restricted unpickler)
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Optional

import numpy as np

from app.core.config import settings
from app.core.errors import BowlIQError

SMPL_NAMES = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
              "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
              "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
              "left_hand", "right_hand"]
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
BODY22 = 22  # SMPL-X body joints (the same names and tree as SMPL's first 22)
FILES = {"smplx": Path("smplx") / "SMPLX_NEUTRAL.npz", "smpl": Path("smpl") / "SMPL_NEUTRAL.pkl"}


def model_path(kind: str) -> Path:
    return settings.models_dir / "body_models" / FILES[kind]


def missing_message(kind: str) -> BowlIQError:
    p = model_path(kind)
    site = "https://smpl-x.is.tue.mpg.de" if kind == "smplx" else "https://smpl.is.tue.mpg.de"
    return BowlIQError("BODY_MODEL_MISSING", f"The {kind.upper()} body model file is missing: {p}",
                       f"Register at {site}, download the neutral model and save it as {p} (see README → "
                       "'3D body: model files'). Until then BowlIQ uses its skeleton-based 3D body.", 500)


class _Chumpy:  # old SMPL pickles hold chumpy arrays: keep their data without importing chumpy
    def __init__(self, *a, **k):
        self.__dict__["state"] = None

    def __setstate__(self, state):
        self.__dict__["state"] = state

    def array(self) -> np.ndarray:
        st = self.__dict__["state"] or {}
        return np.asarray(st.get("x", st.get("a", np.zeros(0))))


class _Unpickler(pickle.Unpickler):
    SAFE: ClassVar[set[tuple[str, str]]] = {("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"),
            ("numpy._core.multiarray", "_reconstruct"), ("scipy.sparse.csc", "csc_matrix"),
            ("scipy.sparse._csc", "csc_matrix"), ("scipy.sparse.csr", "csr_matrix"), ("scipy.sparse._csr", "csr_matrix"),
            ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Chumpy
        if (module, name) in self.SAFE:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a body model file")


def _arr(x) -> np.ndarray:
    if isinstance(x, _Chumpy):
        return x.array()
    if hasattr(x, "toarray"):
        return x.toarray()
    return np.asarray(x)


@dataclass
class BodyModel:
    kind: str
    v_template: np.ndarray  # (V, 3)
    shapedirs: np.ndarray  # (V, 3, B)
    J_regressor: np.ndarray  # (J, V)
    weights: np.ndarray  # (V, J)
    parents: list[int]
    faces: np.ndarray  # (Fc, 3)
    n_joints: int  # joints used (22 body joints for SMPL-X, 24 for SMPL)

    @classmethod
    def load(cls, kind: str, path: Optional[Path] = None) -> "BodyModel":
        p = path or model_path(kind)
        if not p.exists():
            raise missing_message(kind)
        if p.suffix == ".npz":
            d = dict(np.load(p, allow_pickle=False))
        else:
            with open(p, "rb") as f:
                d = _Unpickler(f, encoding="latin1").load()
        kt = _arr(d["kintree_table"]).astype(np.int64)
        parents = [int(x) for x in kt[0]]
        parents[0] = -1
        nj = BODY22 if kind == "smplx" else min(24, len(parents))
        W = _arr(d["weights"]).astype(float)
        W = W[:, :nj] / np.maximum(W[:, :nj].sum(1, keepdims=True), 1e-9)  # hands/face weights folded onto the body
        return cls(kind=kind, v_template=_arr(d["v_template"]).astype(float), shapedirs=_arr(d["shapedirs"]).astype(float),
                   J_regressor=_arr(d["J_regressor"]).astype(float)[:nj], weights=W, parents=parents[:nj],
                   faces=_arr(d["f"]).astype(np.int64), n_joints=nj)

    def shaped(self, betas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(rest vertices, rest joints) for a shape vector."""
        b = np.zeros(self.shapedirs.shape[-1])
        b[:min(len(betas), len(b))] = np.asarray(betas, float)[:len(b)]
        v = self.v_template + self.shapedirs @ b
        return v, self.J_regressor @ v

    def skin_top4(self) -> tuple[np.ndarray, np.ndarray]:
        """(joint indices (V, 4), weights (V, 4)): the 4 largest skinning weights per vertex, renormalised."""
        idx = np.argsort(-self.weights, axis=1)[:, :4]
        w = np.take_along_axis(self.weights, idx, 1)
        w = w / np.maximum(w.sum(1, keepdims=True), 1e-9)
        return idx.astype(np.uint16), w.astype(np.float32)


def lbs(model: BodyModel, betas: np.ndarray, world_rot: np.ndarray, world_pos: np.ndarray) -> np.ndarray:
    """Posed vertices (F, V, 3) from per-frame joint world rotations (F, J, 4) and positions (F, J, 3), without pose
    corrective blend shapes (the GLB is skinned the same way, so the viewer matches)."""
    from app.pipeline.body3d.rig import qrot
    v, jr = model.shaped(betas)
    out = np.zeros((world_rot.shape[0], len(v), 3))
    for j in range(model.n_joints):
        w = model.weights[:, j]
        nz = w > 1e-6
        if not nz.any():
            continue
        local = v[nz] - jr[j]
        posed = qrot(world_rot[:, j:j + 1], local[None]) + world_pos[:, j:j + 1]
        out[:, nz] += w[nz, None] * posed
    return out
