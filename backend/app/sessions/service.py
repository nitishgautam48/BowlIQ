"""Session jobs and delivery editing.

A session upload runs as one job (kind "session"): segmentation of the whole video, then each detected delivery is
cut from the original and analysed with the ordinary single-clip pipeline (its own Analysis row and storage folder),
then the per-delivery analytics are computed from the analysis trace. Merging, splitting or adding deliveries queues
a smaller job (kind "session_redo") that re-cuts and re-analyses only the affected deliveries.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable, Optional

from sqlmodel import select

from app.core.config import settings
from app.core.errors import BowlIQError
from app.core.storage import AnalysisFiles
from app.models.db import Analysis, Delivery, Profile, TrainingSession, session, utcnow
from app.sessions import segment

log = logging.getLogger("bowliq.sessions")
ProgressFn = Callable[[str, float], None]


def new_id() -> str:
    return uuid.uuid4().hex[:16]


def session_files(sid: str) -> Path:
    if not sid.isalnum():
        raise BowlIQError("NOT_FOUND", "That session doesn't exist.", "Open your sessions.", 404)
    return settings.session_dir(sid)


def source_video(sid: str) -> Optional[Path]:
    d = session_files(sid)
    for p in d.glob("source.*"):
        return p
    return None


CLIPS_MAP = "clips.json"  # {delivery id: clip file name} for deliveries uploaded as separate clips


def _clip_map(sid: str) -> dict:
    p = session_files(sid) / CLIPS_MAP
    return json.loads(p.read_text()) if p.exists() else {}


def _save_clip_map(sid: str, m: dict) -> None:
    d = session_files(sid)
    d.mkdir(parents=True, exist_ok=True)
    (d / CLIPS_MAP).write_text(json.dumps(m))


def delivery_source(sid: str, did: str) -> Optional[Path]:
    """The video a delivery is cut from: its own uploaded clip, else the session video."""
    name = _clip_map(sid).get(did)
    if name:
        p = session_files(sid) / "clips" / name
        return p if p.exists() else None
    return source_video(sid)


def is_clip(sid: str, did: str) -> bool:
    return did in _clip_map(sid)


def add_clip(sid: str, owner: str, path: Path, duration_s: float) -> str:
    """A separately uploaded clip becomes one delivery spanning the whole clip."""
    did = new_id()
    d = session_files(sid) / "clips"
    d.mkdir(parents=True, exist_ok=True)
    dest = d / f"{did}{path.suffix.lower()}"
    path.replace(dest)
    m = _clip_map(sid)
    m[did] = dest.name
    _save_clip_map(sid, m)
    with session() as s:
        n = len(s.exec(select(Delivery.id).where(Delivery.session_id == sid)).all())
        s.add(Delivery(id=did, session_id=sid, owner_id=owner, number=n + 1, start_s=0.0, end_s=float(duration_s),
                       detect_confidence="clip", detect_reason="Uploaded as its own clip.", status="detected"))
        s.commit()
    renumber(sid)
    return did


def profile_params(owner: str) -> dict:
    with session() as s:
        p = s.get(Profile, owner)
    return {"bowler_name": (p.name if p else None) or "Me", "bowler_height_cm": p.height_cm if p else None,
            **({"bowling_arm": p.bowling_arm} if p and p.bowling_arm in ("right", "left") else {})}


def _set_session(sid: str, **fields) -> None:
    with session() as s:
        ts = s.get(TrainingSession, sid)
        if ts is None:
            return
        for k, v in fields.items():
            setattr(ts, k, v)
        ts.updated_at = utcnow()
        s.add(ts)
        s.commit()


def _set_delivery(did: str, **fields) -> None:
    with session() as s:
        d = s.get(Delivery, did)
        if d is None:
            return
        for k, v in fields.items():
            setattr(d, k, v)
        s.add(d)
        s.commit()


def renumber(sid: str) -> None:
    with session() as s:
        ds = s.exec(select(Delivery).where(Delivery.session_id == sid).order_by(Delivery.start_s)).all()
        for i, d in enumerate(ds, 1):
            if d.number != i:
                d.number = i
                s.add(d)
        s.commit()


def drop_analysis(analysis_id: Optional[str]) -> None:
    """Delete a delivery's previous analysis (row + files)."""
    if not analysis_id:
        return
    with session() as s:
        a = s.get(Analysis, analysis_id)
        if a is not None:
            s.delete(a)
            s.commit()
    AnalysisFiles(analysis_id).delete()


def to_json(obj) -> str:
    """JSON with NumPy scalars/arrays converted (analytics results are built from NumPy arithmetic)."""
    import numpy as np

    def conv(o):
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"{type(o).__name__} is not JSON serialisable")
    return json.dumps(obj, default=conv, allow_nan=False)


def delivery_analytics(analysis_id: str) -> dict:
    """Per-delivery analytics from the analysis trace (kinematic sequence, COM, action type, phases)."""
    from app.analytics import action_type, com, kinematic_sequence, phases
    from app.analytics.trace import TRACE_FILE, load_trace
    tr = load_trace(AnalysisFiles(analysis_id).dir / TRACE_FILE)
    if tr is None:
        return {"available": False, "reason": "No analysis trace (analysed before sessions existed, or it failed)."}
    out: dict = {"available": True, "has_3d": tr.has_3d}
    for name, fn in (("kinematic_sequence", kinematic_sequence.analyse), ("com", com.analyse),
                     ("action_type", action_type.analyse), ("phases", phases.analyse)):
        try:
            out[name] = fn(tr)
        except Exception:  # one module failing never hides the others
            log.exception("analytics %s failed for %s", name, analysis_id)
            out[name] = None
    return out


def link_input(src: Path, dst: Path) -> None:
    """Give the analysis its input without copying: a hard link to the source (the pipeline only unlinks its own name),
    or a copy where links aren't possible (another drive)."""
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def delivery_trim(src: Path, start_s: float, end_s: float) -> dict:
    """Trim params for a delivery's span in its source; none when the span is the whole file (a clip as uploaded)."""
    from app.pipeline.quality import probe_video
    dur = probe_video(src).duration_s
    if start_s <= 0.02 and end_s >= dur - 0.05:
        return {}
    return {"trim_start_s": round(max(0.0, start_s), 3), "trim_end_s": round(min(dur, end_s), 3)}


def analyse_delivery(did: str, owner: str, params: dict, on_progress: Optional[ProgressFn] = None) -> None:
    """Cut, analyse and compute analytics for one delivery; failures are stored on the delivery, never raised."""
    from app.core import jobs
    from app.pipeline.orchestrator import run_analysis

    with session() as s:
        d = s.get(Delivery, did)
        if d is None:
            return
        sid, start, end, old = d.session_id, d.start_s, d.end_s, d.analysis_id
    src = delivery_source(sid, did)
    if src is None:
        _set_delivery(did, status="failed", error_code="NO_VIDEO", error_message="The session video is missing.")
        return
    drop_analysis(old)
    aid = new_id()
    files = AnalysisFiles(aid).ensure()
    _set_delivery(did, status="analysing", progress=0, stage="Cutting the clip", analysis_id=None, error_code=None,
                  error_message=None, ball_speed_kmh=None, analytics_json="{}")
    last = [0.0]

    def stage(st: str, p: float) -> None:
        now = time.monotonic()
        if now - last[0] >= 1.0 or p >= 99:
            last[0] = now
            _set_delivery(did, stage=st, progress=int(max(0, min(99, p))))
        if on_progress:
            on_progress(st, p)

    try:
        # Analyse the ORIGINAL file exactly like a single-clip upload: no re-encoded cut (re-encoding lost slow-motion
        # metadata and variable-frame-rate timing and moved key moments), just the delivery's span as a trim.
        p = {**params, **delivery_trim(src, start, end)}
        link_input(src, files.input("side", src.suffix.lower() if src.suffix.lower() in (".mp4", ".mov") else ".mp4"))
        hist = jobs.history(owner, params.get("bowler_name") or "Me", aid)
        result = run_analysis(aid, p, hist, stage)
        jobs.save_analysis_and_finish(aid, owner, result)  # no Job row with this id: only the Analysis row is written
        ana = delivery_analytics(aid)
        _set_delivery(did, status="done", progress=100, stage="Done", analysis_id=aid,
                      ball_speed_kmh=result["ball_speed"]["value_kmh"], analytics_json=to_json(ana))
    except BowlIQError as exc:
        files.delete()
        _set_delivery(did, status="failed", stage="Failed", error_code=exc.code, error_message=f"{exc.message} {exc.fix}")
    except Exception:
        err = uuid.uuid4().hex[:8]
        log.exception("Delivery %s crashed (error %s)", did, err)
        files.delete()
        _set_delivery(did, status="failed", stage="Failed", error_code="INTERNAL_ERROR",
                      error_message=f"Something went wrong analysing this delivery (error {err}).")


def run_session_job(job_id: str, owner: str, params: dict, progress: ProgressFn) -> None:
    """kind "session": segment the uploaded video, then analyse every delivery."""
    sid = params["session_id"]
    src = source_video(sid)
    if src is None:
        raise BowlIQError("NO_VIDEO", "The session video is missing.", "Upload it again.", 400)
    _set_session(sid, status="processing", error_message=None)
    try:
        from app.pipeline.quality import probe_video
        meta = probe_video(src)
        progress("Finding deliveries", 1)
        work = session_files(sid)
        found = segment.segment_video(src, work, meta.duration_s, lambda p: progress("Finding deliveries", 1 + 0.25 * p))
        with session() as s:  # a new upload replaces the session's deliveries
            for d in s.exec(select(Delivery).where(Delivery.session_id == sid)).all():
                drop_analysis(d.analysis_id)
                s.delete(d)
            for i, f in enumerate(found, 1):
                s.add(Delivery(id=new_id(), session_id=sid, owner_id=owner, number=i, start_s=f.clip_start_s,
                               end_s=f.clip_end_s, release_s=f.release_s, detect_confidence=f.confidence,
                               detect_reason=f.reason))
            s.commit()
        if not found:
            _set_session(sid, status="review" if params.get("review") else "ready",
                         error_message="No deliveries were found in this video. Add them by hand (Add delivery at the "
                                       "release time) or check the camera view.")
            return
        if params.get("review"):  # the user checks the filmstrip (merge / split / trim / delete) before analysis
            with session() as s:
                for d in s.exec(select(Delivery).where(Delivery.session_id == sid)).all():
                    d.status = "detected"
                    s.add(d)
                s.commit()
            _set_session(sid, status="review")
            return
        analyse_all(sid, owner, params, progress, start_pct=27)
        _set_session(sid, status="ready")
    except BaseException as exc:
        _set_session(sid, status="failed", error_message=getattr(exc, "message", "The session couldn't be processed."))
        raise


def analyse_all(sid: str, owner: str, params: dict, progress: ProgressFn, start_pct: float = 0.0,
                only: Optional[list[str]] = None) -> None:
    with session() as s:
        q = select(Delivery).where(Delivery.session_id == sid).order_by(Delivery.start_s)
        ds = [(d.id, d.number) for d in s.exec(q).all() if only is None or d.id in only]
    n = len(ds)
    for i, (did, num) in enumerate(ds):
        base = start_pct + (99 - start_pct) * i / max(n, 1)
        span = (99 - start_pct) / max(n, 1)
        analyse_delivery(did, owner, params,
                         lambda st, p, num=num, base=base, span=span:
                         progress(f"Delivery {num} of {n}: {st}", base + span * p / 100.0))


def run_redo_job(job_id: str, owner: str, params: dict, progress: ProgressFn) -> None:
    """kind "session_redo": re-cut and re-analyse the listed deliveries (after merge / split / add)."""
    sid = params["session_id"]
    _set_session(sid, status="processing")
    try:
        analyse_all(sid, owner, params, progress, only=params["delivery_ids"])
    finally:
        renumber(sid)
        _set_session(sid, status="ready")


# ───────────────────────────── editing ─────────────────────────────

def _deliveries(s, sid: str) -> list[Delivery]:
    return list(s.exec(select(Delivery).where(Delivery.session_id == sid).order_by(Delivery.start_s)).all())


def merge(sid: str, ids: list[str]) -> str:
    """Merge adjacent deliveries into one spanning them all (a delivery detected twice, or cut in two)."""
    with session() as s:
        ds = _deliveries(s, sid)
        pos = [i for i, d in enumerate(ds) if d.id in ids]
        if len(pos) < 2 or len(pos) != len(set(ids)):
            raise BowlIQError("INVALID_REQUEST", "Choose at least two deliveries of this session to merge.",
                              "Pick neighbouring deliveries.", 400)
        if pos != list(range(pos[0], pos[-1] + 1)):
            raise BowlIQError("INVALID_REQUEST", "Only neighbouring deliveries can be merged.",
                              "Pick deliveries next to each other.", 400)
        if any(is_clip(sid, ds[i].id) for i in pos):
            raise BowlIQError("INVALID_REQUEST", "Separately uploaded clips can't be merged.",
                              "Delete the extra one instead.", 400)
        keep, rest = ds[pos[0]], [ds[i] for i in pos[1:]]
        keep.end_s = max(d.end_s for d in [keep, *rest])
        keep.status = "detected" if keep.status == "detected" else "pending"
        keep.progress, keep.detect_reason = 0, "Merged by hand."
        for d in rest:
            drop_analysis(d.analysis_id)
            s.delete(d)
        s.add(keep)
        s.commit()
        kid = keep.id
    renumber(sid)
    return kid


def split(sid: str, did: str, at_s: float) -> list[str]:
    """Split one delivery's clip at at_s (seconds in the session video) into two deliveries."""
    with session() as s:
        d = s.get(Delivery, did)
        if d is None or d.session_id != sid:
            raise BowlIQError("NOT_FOUND", "That delivery isn't in this session.", "Reload the session.", 404)
        if not (d.start_s + settings.min_duration_s <= at_s <= d.end_s - settings.min_duration_s):
            raise BowlIQError("INVALID_REQUEST", f"Split between {d.start_s + 1:.1f} s and {d.end_s - 1:.1f} s.",
                              "Each part needs at least a second of video.", 400)
        st = "detected" if d.status == "detected" else "pending"
        new = Delivery(id=new_id(), session_id=sid, owner_id=d.owner_id, number=d.number + 1, start_s=at_s,
                       end_s=d.end_s, detect_reason="Split by hand.", status=st)
        d.end_s, d.status, d.progress, d.detect_reason = at_s, st, 0, "Split by hand."
        s.add(d)
        s.add(new)
        s.commit()
        ids = [d.id, new.id]
    m = _clip_map(sid)
    if d.id in m:  # both halves are cut from the same clip
        m[ids[1]] = m[d.id]
        _save_clip_map(sid, m)
    renumber(sid)
    return ids


def trim(sid: str, did: str, start_s: float, end_s: float) -> str:
    """Change a delivery's span (seconds in its source). Returns its status afterwards."""
    with session() as s:
        d = s.get(Delivery, did)
        if d is None or d.session_id != sid:
            raise BowlIQError("NOT_FOUND", "That delivery isn't in this session.", "Reload the session.", 404)
        if end_s - start_s < settings.min_duration_s or start_s < 0:
            raise BowlIQError("INVALID_REQUEST", "A delivery needs at least a second of video.",
                              "Widen the trim.", 400)
        if end_s - start_s > settings.max_duration_s:
            raise BowlIQError("INVALID_REQUEST", f"A delivery can be at most {settings.max_duration_s:g} s long.",
                              "Trim it to one delivery.", 400)
        d.start_s, d.end_s = float(start_s), float(end_s)
        if d.status != "detected":
            d.status, d.progress = "pending", 0
        s.add(d)
        s.commit()
        st = d.status
    renumber(sid)
    return st


def add(sid: str, owner: str, release_s: float) -> str:
    """Add a delivery the automatic pass missed, around a release time."""
    src = source_video(sid)
    with session() as s:
        ts = s.get(TrainingSession, sid)
        dur = (ts.source_duration_s if ts else None) or 1e9
    if src is None or not (0 <= release_s <= dur):
        raise BowlIQError("INVALID_REQUEST", "The release time is outside the session video.", "Pick a time in the video.", 400)
    did = new_id()
    with session() as s:
        ts = s.get(TrainingSession, sid)
        st = "detected" if ts is not None and ts.status == "review" else "pending"
        s.add(Delivery(id=did, session_id=sid, owner_id=owner, start_s=max(0.0, release_s - segment.PRE_S),
                       end_s=min(dur, release_s + segment.POST_S), release_s=release_s, detect_confidence="manual",
                       detect_reason="Added by hand.", status=st))
        s.commit()
    renumber(sid)
    return did


def remove(sid: str, did: str) -> None:
    with session() as s:
        d = s.get(Delivery, did)
        if d is None or d.session_id != sid:
            raise BowlIQError("NOT_FOUND", "That delivery isn't in this session.", "Reload the session.", 404)
        aid = d.analysis_id
        s.delete(d)
        s.commit()
    drop_analysis(aid)
    m = _clip_map(sid)
    if m.pop(did, None) is not None:
        _save_clip_map(sid, m)
    renumber(sid)


def delete_session(sid: str) -> None:
    import shutil
    with session() as s:
        for d in _deliveries(s, sid):
            drop_analysis(d.analysis_id)
            s.delete(d)
        ts = s.get(TrainingSession, sid)
        if ts is not None:
            s.delete(ts)
        s.commit()
    shutil.rmtree(session_files(sid), ignore_errors=True)


def thumbnail(sid: str, did: str, frac: float, width: int = 320) -> Optional[bytes]:
    """JPEG of a delivery at a fraction (0–1) of its span, for the filmstrip."""
    import cv2
    with session() as s:
        d = s.get(Delivery, did)
    if d is None or d.session_id != sid:
        return None
    src = delivery_source(sid, did)
    if src is None:
        return None
    t = d.start_s + max(0.0, min(1.0, frac)) * (d.end_s - d.start_s)
    cap = cv2.VideoCapture(str(src))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
    finally:
        cap.release()
    if not ok:
        return None
    h, w = fr.shape[:2]
    fr = cv2.resize(fr, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None
