"""Optional SAM 3.1 bowler tracking (tracking.sam in config/pipeline.yaml).

SAM 3.1 runs in its own Python 3.12 environment (sam_runner.py) and returns every person's mask on every frame. Here
the bowler is picked among them (the mask that covers the seed box: the user's tap or the best run-up candidate), and
on each frame the pose detection whose joints lie inside the bowler's mask becomes the bowler's pose. Joints still
come from the pose engine, so everything downstream is unchanged; SAM only decides WHO the bowler is on each frame,
which survives occlusion (behind the batter, umpire or net) and crowded nets better than motion + appearance alone.

Any problem (not set up, no GPU, timeout, the bowler not found in SAM's output) returns None and the regular tracker
is used, exactly as without SAM.
"""
from __future__ import annotations

import logging
import shutil
import subprocess  # nosec B404 (fixed argv, no shell)
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.pipeline.params import P

log = logging.getLogger("bowliq.sam")
_avail: dict[str, tuple[bool, str]] = {}


def S():
    return P.tracking.sam


def mode() -> str:
    """tracking.sam.mode, or BOWLIQ_SAM_MODE when set (e.g. scripts/regression.py --sam)."""
    import os
    return (os.getenv("BOWLIQ_SAM_MODE") or str(S().mode)).strip().lower()


def enabled() -> bool:
    return mode() in ("auto", "on")


def available() -> tuple[bool, str]:
    """(ready, reason). Checked once per process: SAM's Python exists and can import sam3 with a CUDA GPU."""
    py = str(S().python)
    if py in _avail:
        return _avail[py]
    if not (shutil.which(py) or Path(py).exists()):
        _avail[py] = (False, f"SAM 3.1's Python ({py}, tracking.sam.python) wasn't found.")
        return _avail[py]
    code = "import sam3, torch; import sys; sys.exit(0 if torch.cuda.is_available() else 3)"
    try:
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=120, check=False)  # nosec B603
        ok = r.returncode == 0
        why = "" if ok else ("SAM 3.1 needs an NVIDIA GPU with CUDA in its environment." if r.returncode == 3 else
                             f"The sam3 package couldn't be imported with {py}: "
                             f"{((r.stderr or '').strip().splitlines() or ['no output'])[-1][:200]}")
    except Exception as exc:  # timeout, permissions
        ok, why = False, f"Checking SAM 3.1 failed ({type(exc).__name__})."
    _avail[py] = (ok, why)
    return _avail[py]


@dataclass
class SamMasks:
    obj_ids: np.ndarray  # (K,)
    masks: np.ndarray  # (F, K, h, w) bool
    width: int  # clip size the masks cover
    height: int

    @property
    def scale(self) -> tuple[float, float]:
        h, w = self.masks.shape[2:]
        return w / self.width, h / self.height


def load(path: Path) -> SamMasks:
    z = np.load(path)
    shape = tuple(int(v) for v in z["shape"])
    masks = np.unpackbits(z["masks"], axis=-1, count=shape[-1]).astype(bool).reshape(shape)
    W, H = (int(v) for v in z["size"])
    return SamMasks(z["obj_ids"], masks, W, H)


def run(video: str, seed_frame: int, runner=None) -> Optional[SamMasks]:
    """Run SAM 3.1 on the clip; None on any failure. `runner(cmd) -> returncode` is for tests."""
    s = S()
    with tempfile.TemporaryDirectory(prefix="bowliq_sam_") as tmp:
        out = Path(tmp) / "masks.npz"
        cmd = [str(s.python), str(Path(__file__).with_name("sam_runner.py")), "--video", str(video), "--out", str(out),
               "--frame", str(int(seed_frame)), "--prompt", str(s.prompt), "--mask_max_side", str(int(s.mask_max_side))]
        if s.checkpoint:
            cmd += ["--checkpoint", str(s.checkpoint)]
        if s.use_fa3:
            cmd.append("--use_fa3")
        try:
            if runner is not None:
                code, msg = runner(cmd), ""
            else:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=int(s.timeout_s), check=False)  # nosec B603
                code = r.returncode
                msg = next((ln.split("=", 1)[1] for ln in (r.stdout or "").splitlines() if ln.startswith("BOWLIQ_SAM_ERROR=")),
                           (r.stderr or "").strip()[-300:])
        except subprocess.TimeoutExpired:
            log.warning("SAM 3.1 timed out after %s s; using the regular tracker", s.timeout_s)
            return None
        if code != 0 or not out.exists():
            log.warning("SAM 3.1 failed (exit %s): %s; using the regular tracker", code, msg)
            return None
        try:
            return load(out)
        except Exception as exc:
            log.warning("SAM 3.1 output unreadable (%s); using the regular tracker", type(exc).__name__)
            return None


def _to_mask(xy: np.ndarray, sm: SamMasks) -> np.ndarray:
    sx, sy = sm.scale
    return np.stack([xy[..., 0] * sx, xy[..., 1] * sy], -1)


def bowler_object(sm: SamMasks, frame: int, box: tuple[float, float, float, float]) -> tuple[Optional[int], float]:
    """(column of the bowler's object, share of the seed box it covers) on the seed frame (±3 frames if empty)."""
    F, K, h, w = sm.masks.shape
    if K == 0:
        return None, 0.0
    sx, sy = sm.scale
    x0, y0, x1, y1 = box
    c0, c1 = int(np.clip(np.floor(x0 * sx), 0, w - 1)), int(np.clip(np.ceil(x1 * sx), 1, w))
    r0, r1 = int(np.clip(np.floor(y0 * sy), 0, h - 1)), int(np.clip(np.ceil(y1 * sy), 1, h))
    best, cover = None, 0.0
    for df in (0, 1, -1, 2, -2, 3, -3):
        f = frame + df
        if not (0 <= f < F):
            continue
        area = max(1, (r1 - r0) * (c1 - c0))
        for k in range(K):
            m = sm.masks[f, k]
            inside = float(m[r0:r1, c0:c1].sum())
            # covered share of the box, but a mask much bigger than the box (a group / the background) scores less
            spill = max(1.0, float(m.sum()) / (2.5 * area))
            c = inside / area / spill
            if c > cover:
                best, cover = k, c
        if best is not None and cover > 0:
            break
    return best, cover


def assign(dets: list, sm: SamMasks, k: int, n_joints: int) -> tuple[np.ndarray, Optional[np.ndarray], dict]:
    """Per frame, the detection whose seen joints lie (mostly) inside the bowler's dilated mask. kp (F, J, 3), z, stats."""
    import cv2
    s = S()
    F = len(dets)
    out = np.full((F, n_joints, 3), np.nan)
    zout = np.full((F, n_joints), np.nan)
    has_z = False
    h, w = sm.masks.shape[2:]
    r = max(1, int(round(float(s.dilate_frac) * max(h, w))))
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    with_mask = assigned = 0
    for f in range(min(F, sm.masks.shape[0])):
        m = sm.masks[f, k]
        if not m.any():
            continue
        with_mask += 1
        md = cv2.dilate(m.astype(np.uint8), kernel) > 0
        best, best_share = None, 0.0
        for d in dets[f]:
            kp = d.kp
            seen = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1]) & (np.nan_to_num(kp[:, 2]) >= 0.3)
            if seen.sum() < 4:
                continue
            p = _to_mask(kp[seen, :2], sm)
            cx = np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)
            cy = np.clip(np.round(p[:, 1]).astype(int), 0, h - 1)
            inb = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
            share = float((md[cy, cx] & inb).mean())
            if share > best_share:
                best, best_share = d, share
        if best is not None and best_share >= float(s.min_inside):
            out[f] = best.kp
            if best.z is not None:
                zout[f] = best.z
                has_z = True
            assigned += 1
    return out, (zout if has_z else None), {"frames_with_mask": with_mask, "frames_assigned": assigned}


def follow(raw, dets: list, seed_frame: int, seed_box: tuple[float, float, float, float], n_joints: int,
           runner=None) -> Optional[tuple[np.ndarray, Optional[np.ndarray], dict]]:
    """The bowler's pose chosen by SAM 3.1 masks, or None (then the regular tracker is used). The SAM run is cached on
    `raw`, so trying another candidate doesn't run SAM again."""
    if not enabled() or not getattr(raw, "video", None):
        return None
    if runner is None:
        ok, why = available()
        if not ok:
            (log.warning if mode() == "on" else log.info)("SAM 3.1 tracking unavailable: %s", why)
            return None
    sm = getattr(raw, "sam_cache", None)
    if sm is None:
        sm = run(raw.video, seed_frame, runner=runner)
        if sm is None:
            return None
        raw.sam_cache = sm
    if (sm.width, sm.height) != (raw.width, raw.height):
        log.warning("SAM 3.1 masks are %sx%s but the clip is %sx%s; using the regular tracker", sm.width, sm.height,
                    raw.width, raw.height)
        return None
    k, cover = bowler_object(sm, seed_frame, seed_box)
    if k is None or cover < float(S().min_seed_overlap):
        log.info("SAM 3.1 didn't find the chosen bowler (best cover %.2f); using the regular tracker", cover)
        return None
    kp, z, stats = assign(dets, sm, k, n_joints)
    stats.update({"object": int(sm.obj_ids[k]), "objects": int(len(sm.obj_ids)), "seed_cover": round(cover, 3)})
    if stats["frames_assigned"] == 0:
        return None
    return kp, z, stats
