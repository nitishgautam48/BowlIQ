"""Automatic delivery segmentation of a long session video (up to 10 minutes).

1. A light proxy of the video (SEG_FPS frames per second, short side ≤ SEG_SIZE px) gets one pose pass for every
   person in view (MediaPipe on the CPU is enough at this size: about 2–4 minutes for 10 minutes of video).
2. People are linked into tracks (position, size, appearance).
3. On each track: travel speed in body heights per second (image motion of the hips plus approach/recede from the
   change of body size, so side-on, front-on and behind views all work). A RUN-UP is travel above RUN_BH_S for at
   least RUN_MIN_S covering RUN_MIN_BH body heights.
4. RELEASE: near the end of a run-up (RELEASE_BEFORE_S before to RELEASE_AFTER_S after it ends) the GATHER — the
   arms up, a wrist at least WRIST_ABOVE_BH body heights above the nose for 2 of 3 consecutive frames (single
   frames are keypoint noise during the fast arm swing). Release is about GATHER_TO_RELEASE_S later; the clip
   analysis finds the exact frame. Run-ups without a gather (walking back, a fielder chasing) are ignored.
5. END OF FOLLOW-THROUGH: travel back under STOP_BH_S for STOP_MIN_S, at most FOLLOW_MAX_S after release.
6. Each delivery is cut from the ORIGINAL video at full quality from release − PRE_S to release + POST_S. PRE_S
   covers 1.5 s before back foot contact (BFC comes 0.15–0.5 s before release); the analysis then finds the exact
   BFC, FFC and release inside the clip.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from app.pipeline.tracking import Det, _build_tracks, body_size
from app.pipeline.types import J

SEG_FPS = 15.0
SEG_SIZE = 720
RUN_BH_S = 1.2
RUN_MIN_S = 0.6
RUN_MIN_BH = 1.5
RELEASE_BEFORE_S = 1.0
RELEASE_AFTER_S = 0.8
WRIST_ABOVE_BH = 0.15
GATHER_TO_RELEASE_S = 0.35
STOP_BH_S = 0.5
STOP_MIN_S = 0.3
FOLLOW_MAX_S = 2.5
PRE_S = 2.5  # release − this: covers 1.5 s before BFC plus the segmentation's timing error (±0.5 s)
POST_S = 1.5
STITCH_GAP_S = 0.6
STITCH_BODIES = 1.5
MIN_GAP_S = 3.0  # two releases closer than this are the same delivery


@dataclass
class Found:
    release_s: float
    runup_start_s: float
    end_s: float
    clip_start_s: float
    clip_end_s: float
    confidence: str
    reason: str
    track: int

    def to_dict(self) -> dict:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    ok = np.isfinite(x)
    v = np.where(ok, x, 0.0)
    ker = np.ones(k)
    num = np.convolve(v, ker, "same")
    den = np.convolve(ok.astype(float), ker, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den == 0] = np.nan
    return out


def track_signals(t: dict, fps: float, n: int) -> dict[str, np.ndarray]:
    """Per-frame signals of one track on the full frame grid (NaN where the person isn't seen)."""
    hip = np.full((n, 2), np.nan)
    size = np.full(n, np.nan)
    wrist_up = np.full(n, np.nan)
    for f, kp in zip(t["f"], t["kp"], strict=True):
        lh, rh = kp[J["left_hip"], :2], kp[J["right_hip"], :2]
        if np.isfinite(lh).all() and np.isfinite(rh).all():
            hip[f] = 0.5 * (lh + rh)
        s = body_size(kp)
        size[f] = s if np.isfinite(s) and s > 0 else np.nan
        nose = kp[J["nose"], 1]
        wy = np.nanmin([kp[J["left_wrist"], 1], kp[J["right_wrist"], 1]])  # image y down: smaller = higher
        if np.isfinite(nose) and np.isfinite(wy) and np.isfinite(size[f]):
            wrist_up[f] = (nose - wy) / size[f]
    k = max(1, int(round(0.25 * fps)) | 1)
    hs = np.stack([_smooth(hip[:, 0], k), _smooth(hip[:, 1], k)], 1)
    ss = _smooth(size, k)
    v_img = np.hypot(*np.gradient(hs, axis=0).T) * fps / ss
    v_depth = np.abs(np.gradient(np.log(ss))) * fps  # approaching / receding: body size changing
    travel = _smooth(np.nan_to_num(v_img, nan=0.0) + np.nan_to_num(v_depth, nan=0.0), k)
    travel[~np.isfinite(ss)] = np.nan
    return {"travel": travel, "wrist_up": wrist_up, "size": ss}


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, f, n = [], 0, len(mask)
    while f < n:
        if mask[f]:
            g = f
            while g < n and mask[g]:
                g += 1
            out.append((f, g - 1))
            f = g
        else:
            f += 1
    return out


def stitch(tracks: list[dict], fps: float) -> list[dict]:
    """Join track pieces broken by missed detections or motion blur: a track that ends, and another that starts
    within STITCH_GAP_S where the first one's motion predicts it (within STITCH_BODIES body sizes)."""
    tracks = sorted(tracks, key=lambda t: t["f"][0])
    out: list[dict] = []
    for t in tracks:
        best, bd = None, np.inf
        for o in out:
            gap = t["f"][0] - o["f"][-1]
            if not (0 <= gap <= STITCH_GAP_S * fps):  # 0: both pieces seen on the same frame (a duplicate detection)
                continue
            c = np.asarray(o["c"])
            v = (c[-1] - c[max(0, len(c) - 4)]) / max(1, min(3, len(c) - 1))  # px per frame, last few frames
            pred = c[-1] + v * gap
            s = float(np.nanmedian(o["s"][-5:]))
            d = float(np.linalg.norm(np.asarray(t["c"][0]) - pred)) / max(s, 1e-6)
            if d < STITCH_BODIES and d < bd:
                best, bd = o, d
        if best is None:
            out.append({k: (list(v) if isinstance(v, list) else v) for k, v in t.items()})
        else:
            skip = 1 if t["f"][0] == best["f"][-1] else 0
            for k in ("f", "c", "s", "kp"):
                best[k] = list(best[k]) + list(t[k])[skip:]
            best["last_f"] = t["last_f"]
    return out


def find_deliveries(dets: list[list[Det]], fps: float, duration_s: float) -> list[Found]:
    n = len(dets)
    tracks = [t for t in stitch(_build_tracks(dets, range(n), fps), fps) if len(t["f"]) >= RUN_MIN_S * fps]
    found: list[Found] = []
    for ti, t in enumerate(tracks):
        sig = track_signals(t, fps, n)
        tv, wu = sig["travel"], sig["wrist_up"]
        for a, b in _runs(np.nan_to_num(tv, nan=0.0) > RUN_BH_S):
            if (b - a + 1) / fps < RUN_MIN_S or float(np.nansum(tv[a:b + 1]) / fps) < RUN_MIN_BH:
                continue
            lo, hi = max(a, b - int(RELEASE_BEFORE_S * fps)), min(n - 1, b + int(RELEASE_AFTER_S * fps))
            seg = wu[lo:hi + 1]
            up = np.nan_to_num(seg, nan=-1.0) >= WRIST_ABOVE_BH
            # the gather: arms up for at least 2 of 3 consecutive frames (single frames are keypoint noise during the
            # fast arm swing). Release follows it by about GATHER_TO_RELEASE_S; the clip analysis finds the exact one.
            sustained = [i for i in range(len(up) - 2) if up[i] and up[i:i + 3].sum() >= 2]
            if not sustained:
                continue
            g0 = lo + sustained[0]
            r = min(n - 1, g0 + int(round(GATHER_TO_RELEASE_S * fps)))
            end = min(n - 1, r + int(FOLLOW_MAX_S * fps))
            k = max(1, int(STOP_MIN_S * fps))
            for f in range(r, min(n - k, r + int(FOLLOW_MAX_S * fps))):
                if np.all(np.nan_to_num(tv[f:f + k], nan=0.0) < STOP_BH_S):
                    end = f
                    break
            rel = r / fps
            conf = "High" if len(sustained) >= 2 and (b - a + 1) / fps >= 1.5 * RUN_MIN_S else "Medium"
            found.append(Found(release_s=rel, runup_start_s=a / fps, end_s=end / fps,
                               clip_start_s=max(0.0, rel - PRE_S), clip_end_s=min(duration_s, rel + POST_S),
                               confidence=conf, track=ti,
                               reason=f"Run-up {(b - a + 1) / fps:.1f} s, arms up (gather) at {g0 / fps:.2f} s, release "
                                      f"about {rel:.2f} s."))
    found.sort(key=lambda d: d.release_s)
    merged: list[Found] = []
    for d in found:  # the same delivery seen on two overlapping tracks: keep the more confident
        if merged and d.release_s - merged[-1].release_s < MIN_GAP_S:
            if (d.confidence, -d.track) > (merged[-1].confidence, -merged[-1].track):
                merged[-1] = d
            continue
        merged.append(d)
    return merged


def make_proxy(src: Path, dst: Path) -> float:
    """Low-rate, small copy for the segmentation pass. Returns its fps."""
    from app.core import ffmpeg
    ffmpeg.require_ffmpeg()
    ffmpeg.run([ffmpeg.ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(src), "-an",
                "-vf", f"fps={SEG_FPS:g},scale='if(gt(iw,ih),-2,{SEG_SIZE})':'if(gt(iw,ih),{SEG_SIZE},-2)'",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", str(dst)],
               timeout=1800)
    return SEG_FPS


def segment_video(src: Path, work: Path, duration_s: float, progress: Optional[Callable[[float], None]] = None
                  ) -> list[Found]:
    from app.pipeline.pose import MediaPipePoseEstimator
    proxy = work / "segment_proxy.mp4"
    fps = make_proxy(src, proxy)
    est = MediaPipePoseEstimator(num_poses=4)
    # the pose pass reports progress as a fraction 0–1 of the frames; ours is a percentage
    dets, _w, _h, _dev = est._detect(proxy, fps, [None], (lambda frac: progress(100.0 * frac)) if progress else None)
    proxy.unlink(missing_ok=True)
    return find_deliveries(dets, fps, duration_s)


def cut_clip(src: Path, dst: Path, start_s: float, end_s: float) -> None:
    """Re-encoded cut (frame-accurate, keeps the original resolution and frame rate)."""
    from app.core import ffmpeg
    ffmpeg.run([ffmpeg.ffmpeg_path(), "-y", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-i", str(src),
                "-t", f"{max(0.5, end_s - start_s):.3f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)], timeout=600)


def normalise_recording(src: Path, fps: float | None = None) -> Path:
    """A browser recording (WebM, variable frame rate) → constant-frame-rate MP4 next to it; the original is removed.
    fps: the camera's frame rate as reported by the browser (else 30)."""
    from app.core import ffmpeg
    ffmpeg.require_ffmpeg()
    rate = max(15.0, min(240.0, float(fps or 30.0)))
    dst = src.with_suffix(".mp4")
    ffmpeg.run([ffmpeg.ffmpeg_path(), "-y", "-loglevel", "error", "-i", str(src), "-an", "-fps_mode", "cfr", "-r", f"{rate:g}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(dst)], timeout=1800)
    src.unlink(missing_ok=True)
    return dst
