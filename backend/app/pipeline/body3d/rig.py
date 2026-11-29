"""Skeleton with per-joint local rotations (quaternions x, y, z, w) and a root translation.

World frame: x = the bowler's left at rest, y = up, z = forward; metres.
FK:  R_world[j] = R_world[parent] · R_local[j];  p[j] = p[parent] + R_world[parent] · offset[j];  p[root] = trans.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ───────────────────────────── quaternions (x, y, z, w), vectorised over leading axes ─────────────────────────────

def qnorm(q: np.ndarray) -> np.ndarray:
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], -1)


def qconj(q: np.ndarray) -> np.ndarray:
    return q * np.array([-1, -1, -1, 1.0])


def qrot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (…, 3) by quaternions q (…, 4)."""
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def from_axis_angle(aa: np.ndarray) -> np.ndarray:
    ang = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.maximum(ang, 1e-12)
    return np.concatenate([axis * np.sin(ang / 2), np.cos(ang / 2)], -1)


def to_axis_angle(q: np.ndarray) -> np.ndarray:
    q = qnorm(np.where(q[..., 3:4] < 0, -q, q))
    s = np.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., 3:4])
    return q[..., :3] / np.maximum(s, 1e-12) * ang


def from_matrix(m: np.ndarray) -> np.ndarray:
    """Rotation matrices (…, 3, 3) → quaternions (robust branch selection)."""
    m = np.asarray(m, float)
    out = np.empty(m.shape[:-2] + (4,))
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    cases = [tr, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]]
    k = np.argmax(np.stack(cases, -1), -1)
    for case in range(4):
        sel = k == case
        if not sel.any():
            continue
        M = m[sel]
        if case == 0:
            s = np.sqrt(1.0 + M[:, 0, 0] + M[:, 1, 1] + M[:, 2, 2]) * 2
            q = [(M[:, 2, 1] - M[:, 1, 2]) / s, (M[:, 0, 2] - M[:, 2, 0]) / s, (M[:, 1, 0] - M[:, 0, 1]) / s, 0.25 * s]
        elif case == 1:
            s = np.sqrt(1.0 + M[:, 0, 0] - M[:, 1, 1] - M[:, 2, 2]) * 2
            q = [0.25 * s, (M[:, 0, 1] + M[:, 1, 0]) / s, (M[:, 0, 2] + M[:, 2, 0]) / s, (M[:, 2, 1] - M[:, 1, 2]) / s]
        elif case == 2:
            s = np.sqrt(1.0 + M[:, 1, 1] - M[:, 0, 0] - M[:, 2, 2]) * 2
            q = [(M[:, 0, 1] + M[:, 1, 0]) / s, 0.25 * s, (M[:, 1, 2] + M[:, 2, 1]) / s, (M[:, 0, 2] - M[:, 2, 0]) / s]
        else:
            s = np.sqrt(1.0 + M[:, 2, 2] - M[:, 0, 0] - M[:, 1, 1]) * 2
            q = [(M[:, 0, 2] + M[:, 2, 0]) / s, (M[:, 1, 2] + M[:, 2, 1]) / s, 0.25 * s, (M[:, 1, 0] - M[:, 0, 1]) / s]
        out[sel] = np.stack(q, -1)
    return qnorm(out)


def to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = np.moveaxis(qnorm(q), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def swing(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Minimal rotation taking direction a to direction b (…, 3) → quaternion."""
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    c = np.cross(a, b)
    d = np.sum(a * b, -1, keepdims=True)
    q = np.concatenate([c, 1.0 + d], -1)
    opposite = (d[..., 0] < -0.999999)
    if np.any(opposite):  # 180°: any axis perpendicular to a
        perp = np.cross(a[opposite], np.array([1.0, 0, 0]))
        bad = np.linalg.norm(perp, axis=-1) < 1e-6
        perp[bad] = np.cross(a[opposite][bad], np.array([0, 1.0, 0]))
        q[opposite] = np.concatenate([perp, np.zeros(perp.shape[:-1] + (1,))], -1)
    return qnorm(q)


def slerp(a: np.ndarray, b: np.ndarray, t) -> np.ndarray:
    t = np.asarray(t, float)[..., None] if np.ndim(t) else float(t)
    d = np.sum(a * b, -1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.abs(d)
    theta = np.arccos(np.clip(d, -1, 1))
    s = np.sin(theta)
    small = s < 1e-6
    wa = np.where(small, 1 - t, np.sin((1 - t) * theta) / np.where(small, 1, s))
    wb = np.where(small, t, np.sin(t * theta) / np.where(small, 1, s))
    return qnorm(wa * a + wb * b)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation angle (radians) between quaternions."""
    d = np.abs(np.sum(qnorm(a) * qnorm(b), -1))
    return 2 * np.arccos(np.clip(d, -1, 1))


# ───────────────────────────── rig ─────────────────────────────

@dataclass
class Rig:
    names: list[str]
    parents: list[int]  # -1 for the root; parents come before children
    offsets: np.ndarray  # (J, 3) rest offset of each joint from its parent (root: its rest position)
    local: np.ndarray  # (F, J, 4) local rotations
    trans: np.ndarray  # (F, 3) root position
    fps: float
    source: str = ""
    mesh: Optional[dict] = None  # {"vertices" (V,3) rest, "faces" (Fc,3), "joints" (V,4) int, "weights" (V,4)}
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.local.shape[0])

    def index(self, name: str) -> int:
        return self.names.index(name)

    def world(self) -> tuple[np.ndarray, np.ndarray]:
        """(positions (F, J, 3), world rotations (F, J, 4))."""
        F, Jn = self.local.shape[:2]
        pos = np.zeros((F, Jn, 3))
        rot = np.zeros((F, Jn, 4))
        for j, p in enumerate(self.parents):
            if p < 0:
                rot[:, j] = self.local[:, j]
                pos[:, j] = self.trans
            else:
                rot[:, j] = qmul(rot[:, p], self.local[:, j])
                pos[:, j] = pos[:, p] + qrot(rot[:, p], np.broadcast_to(self.offsets[j], (F, 3)))
        return pos, rot

    def rest_positions(self) -> np.ndarray:
        pos = np.zeros((len(self.names), 3))
        for j, p in enumerate(self.parents):
            pos[j] = self.offsets[j] if p < 0 else pos[p] + self.offsets[j]
        return pos

    def scaled(self, s: float) -> "Rig":
        mesh = None
        if self.mesh is not None:
            mesh = {**self.mesh, "vertices": self.mesh["vertices"] * s}
        return Rig(self.names, self.parents, self.offsets * s, self.local.copy(), self.trans * s, self.fps, self.source,
                   mesh, dict(self.meta))
