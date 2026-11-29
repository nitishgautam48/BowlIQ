"""Per-delivery exports:

  body3d.glb   binary glTF 2.0: the body mesh (SMPL-X from GVHMR, or the stylised mannequin) skinned to the rig,
               animated over the analysed window (joint rotations + root translation), metres, y up, the pitch frame
               of postprocess.PITCH. Viewers (three.js, Blender, Windows 3D Viewer) play it directly.
  body3d.json  per-frame 3D joint positions, angle series, centre of mass + velocity, events, contacts, scale, source
               and the 3D vs 2D agreement table.
Size is capped (body3d.max_glb_mb, default 15 MB): the window is limited to the delivery and, if still too large, the
animation is sampled less often.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from app.pipeline.body3d.rig import Rig

GLB_MAGIC, JSON_CHUNK, BIN_CHUNK = 0x46546C67, 0x4E4F534A, 0x004E4942


class _Buf:
    def __init__(self) -> None:
        self.data = bytearray()
        self.views: list[dict] = []
        self.accessors: list[dict] = []

    def add(self, arr: np.ndarray, ctype: int, typ: str, target: int | None = None, minmax: bool = False) -> int:
        while len(self.data) % 4:
            self.data.append(0)
        raw = np.ascontiguousarray(arr).tobytes()
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            view["target"] = target
        self.views.append(view)
        self.data += raw
        acc = {"bufferView": len(self.views) - 1, "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            a2 = arr.reshape(arr.shape[0], -1)
            acc["min"] = [float(x) for x in a2.min(0)]
            acc["max"] = [float(x) for x in a2.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def write_glb(path: Path, rig: Rig, max_mb: float = 15.0, name: str = "bowler") -> dict:
    """Write the animated skinned body. Returns {bytes, frames, step}."""
    mesh = rig.mesh
    if mesh is None:
        raise ValueError("a rig needs a mesh to export")
    step = 1
    while True:
        glb = _build(rig, mesh, step, name)
        if len(glb) <= max_mb * 1024 * 1024 or step >= 8:
            break
        step *= 2
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(glb)
    tmp.replace(path)
    return {"bytes": len(glb), "frames": len(range(0, rig.n, step)), "step": step}


def _build(rig: Rig, mesh: dict, step: int, name: str) -> bytes:
    b = _Buf()
    v = mesh["vertices"].astype(np.float32)
    f = mesh["faces"].astype(np.uint32).reshape(-1)
    rest = rig.rest_positions()
    pos_acc = b.add(v, 5126, "VEC3", 34962, minmax=True)
    nrm_acc = b.add(_normals(v.astype(float), mesh["faces"]).astype(np.float32), 5126, "VEC3", 34962)
    jnt_acc = b.add(mesh["joints"].astype(np.uint16), 5123, "VEC4", 34962)
    wgt_acc = b.add(mesh["weights"].astype(np.float32), 5126, "VEC4", 34962)
    idx_acc = b.add(f, 5125, "SCALAR", 34963)
    nj = len(rig.names)
    ibm = np.tile(np.eye(4, dtype=np.float32), (nj, 1, 1))
    ibm[:, :3, 3] = -rest  # rest rotations are the identity: the inverse bind is a translation
    ibm_acc = b.add(np.transpose(ibm, (0, 2, 1)).reshape(nj, 16).copy(), 5126, "MAT4")  # glTF is column-major
    frames = np.arange(0, rig.n, step)
    times = (frames / rig.fps).astype(np.float32)
    t_acc = b.add(times, 5126, "SCALAR", minmax=True)
    samplers, channels = [], []
    root = rig.parents.index(-1)
    nodes = []
    for j, nm in enumerate(rig.names):
        kids = [c for c, p in enumerate(rig.parents) if p == j]
        node = {"name": nm, "translation": [float(x) for x in (rig.trans[0] if j == root else rig.offsets[j])],
                "rotation": [float(x) for x in rig.local[0, j]]}
        if kids:
            node["children"] = kids
        nodes.append(node)
        q = rig.local[frames, j].astype(np.float32)
        if np.ptp(q, axis=0).max() > 1e-5 or j == root:
            samplers.append({"input": t_acc, "output": b.add(q, 5126, "VEC4"), "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": j, "path": "rotation"}})
    samplers.append({"input": t_acc, "output": b.add(rig.trans[frames].astype(np.float32), 5126, "VEC3"),
                     "interpolation": "LINEAR"})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": root, "path": "translation"}})
    mesh_node = len(nodes)
    nodes.append({"name": f"{name}_mesh", "mesh": 0, "skin": 0})
    gltf = {
        "asset": {"version": "2.0", "generator": "BowlIQ body3d"},
        "scene": 0, "scenes": [{"nodes": [root, mesh_node]}], "nodes": nodes,
        "meshes": [{"name": name, "primitives": [{"attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc,
                                                                 "JOINTS_0": jnt_acc, "WEIGHTS_0": wgt_acc},
                                                  "indices": idx_acc, "material": 0}]}],
        "materials": [{"name": "matte", "pbrMetallicRoughness": {"baseColorFactor": [0.82, 0.84, 0.88, 1.0],
                                                                 "metallicFactor": 0.0, "roughnessFactor": 0.85}}],
        "skins": [{"joints": list(range(nj)), "inverseBindMatrices": ibm_acc, "skeleton": root}],
        "animations": [{"name": "delivery", "samplers": samplers, "channels": channels}],
        "buffers": [{"byteLength": len(b.data)}], "bufferViews": b.views, "accessors": b.accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    bin_ = bytes(b.data) + b"\0" * ((4 - len(b.data) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    return (struct.pack("<III", GLB_MAGIC, 2, total) + struct.pack("<II", len(js), JSON_CHUNK) + js +
            struct.pack("<II", len(bin_), BIN_CHUNK) + bin_)


def read_glb_json(path: Path) -> dict:
    """The JSON chunk of a GLB (for tests and checks)."""
    raw = path.read_bytes()
    magic, ver, total = struct.unpack("<III", raw[:12])
    if magic != GLB_MAGIC or ver != 2 or total != len(raw):
        raise ValueError(f"{path} isn't a valid GLB 2.0 file")
    n, kind = struct.unpack("<II", raw[12:20])
    if kind != JSON_CHUNK:
        raise ValueError(f"{path}: the first chunk isn't JSON")
    return json.loads(raw[20:20 + n])
