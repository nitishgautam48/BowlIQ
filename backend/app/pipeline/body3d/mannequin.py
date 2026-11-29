"""A clean stylised body mesh for rigs without a body model (the skeleton-based 3D): smooth capsules for the limbs,
a tapered torso, a head, each skinned rigidly to the joint that moves it. Built in the rig's rest pose, in metres."""
from __future__ import annotations

import numpy as np

from app.pipeline.body3d.rig import Rig

# (from joint, to joint, radius at from, radius at to, skinned to) — radii in metres for a 1.8 m adult
PARTS = [
    ("pelvis", "spine", 0.135, 0.14, "pelvis"), ("spine", "thorax", 0.14, 0.15, "spine"),
    ("l_hip", "r_hip", 0.10, 0.10, "pelvis"), ("l_shoulder", "r_shoulder", 0.065, 0.065, "thorax"),
    ("thorax", "nose", 0.055, 0.05, "thorax"),
    ("l_hip", "l_knee", 0.085, 0.06, "l_hip"), ("l_knee", "l_ankle", 0.058, 0.042, "l_knee"),
    ("r_hip", "r_knee", 0.085, 0.06, "r_hip"), ("r_knee", "r_ankle", 0.058, 0.042, "r_knee"),
    ("l_shoulder", "l_elbow", 0.05, 0.042, "l_shoulder"), ("l_elbow", "l_wrist", 0.04, 0.032, "l_elbow"),
    ("r_shoulder", "r_elbow", 0.05, 0.042, "r_shoulder"), ("r_elbow", "r_wrist", 0.04, 0.032, "r_elbow"),
]
RADIAL = 16
RINGS = 6


def capsule(a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and faces of a tapered capsule from a to b (hemispherical caps)."""
    axis = b - a
    L = float(np.linalg.norm(axis))
    z = axis / L if L > 1e-9 else np.array([0, 1.0, 0])
    x = np.cross(z, [0, 0, 1.0]) if abs(z[2]) < 0.9 else np.cross(z, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    rows = []
    for i in range(RINGS + 1):  # cap at a
        th = np.pi / 2 * (1 - i / RINGS)
        rows.append((-ra * np.sin(th), ra * np.cos(th)))
    for i in range(RINGS + 1):  # cap at b
        th = np.pi / 2 * i / RINGS
        rows.append((L + rb * np.sin(th), rb * np.cos(th)))
    ang = np.linspace(0, 2 * np.pi, RADIAL, endpoint=False)
    verts = [a + h * z + r * (np.cos(t) * x + np.sin(t) * y) for h, r in rows for t in ang]
    faces = []
    for i in range(len(rows) - 1):
        for k in range(RADIAL):
            p, q = i * RADIAL + k, i * RADIAL + (k + 1) % RADIAL
            faces += [(p, q + RADIAL, q), (p, p + RADIAL, q + RADIAL)]
    return np.array(verts), np.array(faces)


def sphere(c: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray]:
    return capsule(c - np.array([0, 1e-4, 0]), c + np.array([0, 1e-4, 0]), r, r)


def build(rig: Rig, height_m: float) -> dict:
    """Mesh dict for the rig's rest pose: vertices, faces, joints (V, 4), weights (V, 4)."""
    rest = rig.rest_positions()
    s = height_m / 1.8
    V, Fc, Jn = [], [], []
    off = 0
    for a, b, ra, rb, owner in PARTS:
        if a not in rig.names or b not in rig.names:
            continue
        v, f = capsule(rest[rig.index(a)], rest[rig.index(b)], ra * s, rb * s)
        V.append(v)
        Fc.append(f + off)
        Jn.append(np.full(len(v), rig.index(owner)))
        off += len(v)
    if "nose" in rig.names and "head" in rig.names:  # head: a sphere between nose and head top
        c = 0.5 * (rest[rig.index("nose")] + rest[rig.index("head")])
        v, f = sphere(c, 0.105 * s)
        V.append(v)
        Fc.append(f + off)
        Jn.append(np.full(len(v), rig.index("nose")))
    verts = np.concatenate(V)
    joints = np.zeros((len(verts), 4), np.uint16)
    joints[:, 0] = np.concatenate(Jn)
    weights = np.zeros((len(verts), 4), np.float32)
    weights[:, 0] = 1.0
    return {"vertices": verts, "faces": np.concatenate(Fc).astype(np.int64), "joints": joints, "weights": weights}
