"""Sessions API (v1): profile, training sessions, long-video upload with automatic delivery segmentation, per-delivery
results, delivery editing (merge / split / add / delete), session summary, workload, trends and the pace model.

Every delivery is also an ordinary analysis: /analysis/{analysis_id}/… (video, keypoints, frames, PDF, recompute)
works on it unchanged.
"""
from __future__ import annotations

import json
import re
import contextlib
import datetime as dt
from datetime import timedelta
from pathlib import Path
from typing import Literal, Optional

import anyio
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlmodel import func, select
from starlette.concurrency import run_in_threadpool

from app.api.deps import load_result
from app.core import jobs
from app.core.config import settings
from app.core.errors import BowlIQError
from app.core.security import limiter, require_user, sign_media, verify_media
from app.core.storage import AnalysisFiles, ensure_free_space
from app.models.db import Analysis, Delivery, Profile, TrainingSession, iso_utc, session, utcnow
from app.sessions import segment, service

router = APIRouter(prefix="/api/v1", tags=["sessions"])
ALLOWED_EXT = {".mp4", ".mov", ".webm"}  # WebM: browser recordings, converted to MP4 on arrival
CHUNK = 1 << 20


class ProfileIn(BaseModel):
    name: str = Field("Me", min_length=1, max_length=60)
    height_cm: Optional[float] = Field(None, ge=120, le=230)
    bowling_arm: Optional[Literal["right", "left"]] = None
    bowling_type: Optional[Literal["fast", "fast-medium", "medium", "spin"]] = None
    level: Optional[Literal["junior", "club", "academy", "first-class", "international"]] = None
    goal: Optional[str] = Field(None, max_length=300)


class SessionIn(BaseModel):
    date: Optional[dt.date] = None
    type: Literal["nets", "match"] = "nets"
    notes: Optional[str] = Field(None, max_length=2000)


class SessionPatch(BaseModel):
    date: Optional[dt.date] = None
    type: Optional[Literal["nets", "match"]] = None
    notes: Optional[str] = Field(None, max_length=2000)


class MergeIn(BaseModel):
    delivery_ids: list[str] = Field(..., min_length=2, max_length=10)


class TrimIn(BaseModel):
    start_s: float = Field(..., ge=0)
    end_s: float = Field(..., gt=0)


class SplitIn(BaseModel):
    at_s: float = Field(..., ge=0)


class AddIn(BaseModel):
    release_s: float = Field(..., ge=0)


# ───────────────────────────── helpers ─────────────────────────────

def _profile_dict(p: Optional[Profile]) -> dict:
    if p is None:
        return {"name": "Me", "height_cm": None, "bowling_arm": None, "bowling_type": None, "level": None, "goal": None,
                "updated_at": None}
    return {"name": p.name, "height_cm": p.height_cm, "bowling_arm": p.bowling_arm, "bowling_type": p.bowling_type,
            "level": p.level, "goal": p.goal, "updated_at": iso_utc(p.updated_at)}


def _get_session(sid: str, owner: str) -> TrainingSession:
    service.session_files(sid)  # validates the id
    with session() as s:
        ts = s.get(TrainingSession, sid)
    if ts is None or ts.owner_id != owner:
        raise BowlIQError("NOT_FOUND", "That session doesn't exist.", "Open your sessions and choose another.", 404)
    return ts


def _editable(ts: TrainingSession) -> None:
    if ts.status == "processing":
        raise BowlIQError("SESSION_BUSY", "This session is still being processed.",
                          "Wait until its deliveries are analysed, then edit them.", 409)


def _delivery_dict(d: Delivery, with_analytics: bool = False) -> dict:
    out = {"id": d.id, "number": d.number, "status": d.status, "progress": d.progress, "stage": d.stage,
           "start_s": round(d.start_s, 3), "end_s": round(d.end_s, 3),
           "release_s": None if d.release_s is None else round(d.release_s, 3),
           "detect_confidence": d.detect_confidence, "detect_reason": d.detect_reason, "analysis_id": d.analysis_id,
           "ball_speed_kmh": d.ball_speed_kmh, "error_code": d.error_code, "error_message": d.error_message,
           "clip": service.is_clip(d.session_id, d.id)}
    if with_analytics:
        out["analytics"] = json.loads(d.analytics_json or "{}")
    return out


def _session_dict(ts: TrainingSession, counts: Optional[dict] = None) -> dict:
    return {"id": ts.id, "date": ts.date, "type": ts.type, "notes": ts.notes, "status": ts.status, "job_id": ts.job_id,
            "source_name": ts.source_name, "source_duration_s": ts.source_duration_s, "message": ts.error_message,
            "created_at": iso_utc(ts.created_at), "updated_at": iso_utc(ts.updated_at), **(counts or {})}


def _counts(sid: str) -> dict:
    with session() as s:
        ds = s.exec(select(Delivery.status).where(Delivery.session_id == sid)).all()
    return {"deliveries": len(ds), "analysed": sum(1 for x in ds if x == "done"),
            "failed": sum(1 for x in ds if x == "failed")}


def session_media_user(request: Request, sid: str, exp: Optional[int] = Query(default=None),
                       sig: Optional[str] = Query(default=None), u: Optional[str] = Query(default=None)) -> str:
    """Owner from a Bearer token, or a signed session media link (thumbnails, source video in <img>/<video>)."""
    auth = request.headers.get("authorization")
    if auth:
        return require_user(auth)
    if exp is not None and sig and u and verify_media(f"session-{sid}", u, int(exp), sig):
        return u
    raise BowlIQError("UNAUTHORIZED", "This media link is missing or has expired.", "Reload the page.", 401)


def _maybe_redo(ts: TrainingSession, owner: str, ids: list[str]) -> Optional[str]:
    """Re-analyse edited deliveries — except while the user is still reviewing the filmstrip."""
    with session() as s:
        cur = s.get(TrainingSession, ts.id)
    if cur is not None and cur.status in ("review", "empty"):
        return None
    return _queue_redo(ts, owner, ids)


def _queue_redo(ts: TrainingSession, owner: str, ids: list[str]) -> str:
    job_id = service.new_id()
    params = {"kind": "session_redo", "session_id": ts.id, "delivery_ids": ids, **service.profile_params(owner)}
    jobs.create_job(job_id, owner, params)
    with session() as s:
        row = s.get(TrainingSession, ts.id)
        row.status, row.job_id, row.updated_at = "processing", job_id, utcnow()
        s.add(row)
        s.commit()
    return job_id


# ───────────────────────────── profile ─────────────────────────────

@router.get("/profile")
def get_profile(owner: str = Depends(require_user)) -> dict:
    with session() as s:
        return _profile_dict(s.get(Profile, owner))


@router.put("/profile")
def put_profile(body: ProfileIn, owner: str = Depends(require_user)) -> dict:
    name = re.sub(r"[\x00-\x1f\x7f]", "", re.sub(r"\s+", " ", body.name.strip()))[:60] or "Me"
    with session() as s:
        p = s.get(Profile, owner) or Profile(owner_id=owner)
        p.name, p.height_cm, p.bowling_arm, p.bowling_type = name, body.height_cm, body.bowling_arm, body.bowling_type
        p.level, p.goal, p.updated_at = body.level, body.goal, utcnow()
        s.add(p)
        s.commit()
        s.refresh(p)
        return _profile_dict(p)


# ───────────────────────────── sessions CRUD ─────────────────────────────

@router.post("/sessions", status_code=201)
def create_session(body: SessionIn, owner: str = Depends(require_user)) -> dict:
    ts = TrainingSession(id=service.new_id(), owner_id=owner, date=(body.date or dt.date.today()).isoformat(),
                         type=body.type, notes=body.notes)
    with session() as s:
        s.add(ts)
        s.commit()
        s.refresh(ts)
    return _session_dict(ts, _counts(ts.id))


@router.get("/sessions")
def list_sessions(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                  owner: str = Depends(require_user)) -> list[dict]:
    with session() as s:
        rows = s.exec(select(TrainingSession).where(TrainingSession.owner_id == owner)
                      .order_by(TrainingSession.date.desc(), TrainingSession.created_at.desc())
                      .offset(offset).limit(limit)).all()
    return [_session_dict(ts, _counts(ts.id)) for ts in rows]


@router.get("/sessions/{sid}")
def get_session(sid: str, owner: str = Depends(require_user)) -> dict:
    ts = _get_session(sid, owner)
    return _session_dict(ts, _counts(sid))


@router.patch("/sessions/{sid}")
def patch_session(sid: str, body: SessionPatch, owner: str = Depends(require_user)) -> dict:
    _get_session(sid, owner)
    with session() as s:
        ts = s.get(TrainingSession, sid)
        if body.date is not None:
            ts.date = body.date.isoformat()
        if body.type is not None:
            ts.type = body.type
        if body.notes is not None:
            ts.notes = body.notes
        ts.updated_at = utcnow()
        s.add(ts)
        s.commit()
        s.refresh(ts)
    return _session_dict(ts, _counts(sid))


@router.delete("/sessions/{sid}")
def delete_session(sid: str, owner: str = Depends(require_user)) -> dict:
    ts = _get_session(sid, owner)
    _editable(ts)
    service.delete_session(sid)
    return {"deleted": sid}


# ───────────────────────────── upload + progress ─────────────────────────────

@router.post("/sessions/{sid}/upload")
async def upload_session(sid: str, request: Request, video: UploadFile = File(...), review: Optional[str] = Form(None),
                         fps: Optional[float] = Form(None), owner: str = Depends(require_user)) -> dict:
    from app.pipeline.quality import probe_video

    ts = await run_in_threadpool(_get_session, sid, owner)
    _editable(ts)
    limiter.check(f"analyze:{owner}", settings.rate_analyze_per_min)
    if await run_in_threadpool(jobs.active_jobs, owner) >= settings.max_queued_jobs:
        raise BowlIQError("TOO_MANY_JOBS", f"You already have {settings.max_queued_jobs} analyses waiting or running.",
                          "Wait for them to finish, then upload again.", 429)
    name = video.filename or ""
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise BowlIQError("UNSUPPORTED_FORMAT", f"'{name[:80]}' is not an MP4 or MOV file.",
                          "Export the video as MP4 (H.264) or MOV and upload it again.", 415)
    await run_in_threadpool(ensure_free_space, int(request.headers.get("content-length") or 0))
    d = service.session_files(sid)
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("source.*"):
        old.unlink(missing_ok=True)
    dest = d / f"source{ext}"
    size = 0
    try:
        async with await anyio.open_file(dest, "wb") as f:
            while chunk := await video.read(CHUNK):
                size += len(chunk)
                if size > settings.session_max_upload_bytes:
                    raise BowlIQError("FILE_TOO_LARGE", f"'{name[:80]}' is larger than "
                                      f"{settings.session_max_upload_bytes // (1024 ** 3)} GB.",
                                      "Export at a lower bitrate (1080p is plenty) and upload again.", 413)
                await f.write(chunk)
        if size == 0:
            raise BowlIQError("EMPTY_FILE", f"'{name[:80]}' is empty.", "Choose the video file again.", 400)
        if ext == ".webm":
            dest = await run_in_threadpool(segment.normalise_recording, dest, fps)
        meta = await run_in_threadpool(probe_video, dest)
        if meta.duration_s > settings.session_max_duration_s + 1:
            raise BowlIQError("VIDEO_TOO_LONG", f"The video is {meta.duration_s / 60:.1f} minutes long.",
                              f"Upload up to {settings.session_max_duration_s / 60:.0f} minutes per session "
                              "(split longer sessions into parts).", 400)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    job_id = service.new_id()
    params = {"kind": "session", "session_id": sid, "review": review in ("1", "true", "yes"),
              **service.profile_params(owner)}
    await run_in_threadpool(jobs.create_job, job_id, owner, params)

    def mark() -> None:
        with session() as s:
            row = s.get(TrainingSession, sid)
            row.status, row.job_id, row.source_name, row.source_duration_s = "processing", job_id, name[:200], meta.duration_s
            row.error_message, row.updated_at = None, utcnow()
            s.add(row)
            s.commit()
    await run_in_threadpool(mark)
    return {"job_id": job_id, "session_id": sid, "duration_s": round(meta.duration_s, 2)}


@router.get("/sessions/{sid}/progress")
def session_progress(sid: str, owner: str = Depends(require_user)) -> dict:
    ts = _get_session(sid, owner)
    job = jobs.get_job(ts.job_id, owner) if ts.job_id else None
    with session() as s:
        ds = s.exec(select(Delivery).where(Delivery.session_id == sid).order_by(Delivery.start_s)).all()
    return {"session_id": sid, "status": ts.status, "message": ts.error_message,
            "job": None if job is None else {"id": job.id, "status": job.status, "stage": job.stage,
                                             "progress": job.progress, "error_code": job.error_code,
                                             "error_message": job.error_message},
            "deliveries": [_delivery_dict(d) for d in ds]}


# ───────────────────────────── deliveries ─────────────────────────────

@router.get("/sessions/{sid}/deliveries")
def list_deliveries(sid: str, owner: str = Depends(require_user)) -> list[dict]:
    _get_session(sid, owner)
    with session() as s:
        ds = s.exec(select(Delivery).where(Delivery.session_id == sid).order_by(Delivery.start_s)).all()
    return [_delivery_dict(d, with_analytics=True) for d in ds]


@router.get("/sessions/{sid}/deliveries/{did}")
def get_delivery(sid: str, did: str, owner: str = Depends(require_user)) -> dict:
    _get_session(sid, owner)
    with session() as s:
        d = s.get(Delivery, did)
    if d is None or d.session_id != sid:
        raise BowlIQError("NOT_FOUND", "That delivery isn't in this session.", "Reload the session.", 404)
    out = _delivery_dict(d, with_analytics=True)
    out["result"] = load_result(d.analysis_id, owner) if d.analysis_id else None
    return out


@router.post("/sessions/{sid}/deliveries/merge")
def merge_deliveries(sid: str, body: MergeIn, owner: str = Depends(require_user)) -> dict:
    ts = _get_session(sid, owner)
    _editable(ts)
    kid = service.merge(sid, body.delivery_ids)
    return {"delivery_id": kid, "job_id": _maybe_redo(ts, owner, [kid])}


@router.post("/sessions/{sid}/deliveries/{did}/split")
def split_delivery(sid: str, did: str, body: SplitIn, owner: str = Depends(require_user)) -> dict:
    ts = _get_session(sid, owner)
    _editable(ts)
    ids = service.split(sid, did, body.at_s)
    return {"delivery_ids": ids, "job_id": _maybe_redo(ts, owner, ids)}


@router.post("/sessions/{sid}/deliveries", status_code=201)
def add_delivery(sid: str, body: AddIn, owner: str = Depends(require_user)) -> dict:
    ts = _get_session(sid, owner)
    _editable(ts)
    did = service.add(sid, owner, body.release_s)
    return {"delivery_id": did, "job_id": _maybe_redo(ts, owner, [did])}


@router.patch("/sessions/{sid}/deliveries/{did}")
def trim_delivery(sid: str, did: str, body: TrimIn, owner: str = Depends(require_user)) -> dict:
    """Trim a delivery's span (seconds in its source video)."""
    ts = _get_session(sid, owner)
    _editable(ts)
    if body.end_s <= body.start_s:
        raise BowlIQError("INVALID_REQUEST", "The end must be after the start.", "Move the trim handles.", 400)
    st = service.trim(sid, did, body.start_s, body.end_s)
    return {"delivery_id": did, "job_id": _maybe_redo(ts, owner, [did]) if st == "pending" else None}


@router.post("/sessions/{sid}/analyse")
def analyse_session(sid: str, all_: bool = Query(False, alias="all"), owner: str = Depends(require_user)) -> dict:
    """Analyse every delivery not analysed yet (after reviewing the filmstrip); all=true re-analyses every ball
    (e.g. after a pipeline fix)."""
    ts = _get_session(sid, owner)
    _editable(ts)
    with session() as s:
        ids = [d.id for d in s.exec(select(Delivery).where(Delivery.session_id == sid)).all()
               if all_ or d.status in ("detected", "pending", "failed")]
    if not ids:
        raise BowlIQError("INVALID_REQUEST", "There's nothing to analyse in this session.",
                          "Upload a video or add a delivery first.", 400)
    return {"job_id": _queue_redo(ts, owner, ids), "deliveries": len(ids)}


@router.post("/sessions/{sid}/clips")
async def upload_clips(sid: str, request: Request, clips: list[UploadFile] = File(...), review: Optional[str] = Form(None),
                       fps: Optional[float] = Form(None), owner: str = Depends(require_user)) -> dict:
    """Several short clips, one delivery each (up to 20 per request). With review, analysis waits for /analyse."""
    from app.pipeline.quality import probe_video
    ts = await run_in_threadpool(_get_session, sid, owner)
    _editable(ts)
    if not 1 <= len(clips) <= 20:
        raise BowlIQError("INVALID_REQUEST", "Upload between 1 and 20 clips at a time.", "Choose fewer clips.", 400)
    await run_in_threadpool(ensure_free_space, int(request.headers.get("content-length") or 0))
    tmp = service.session_files(sid) / "incoming"
    tmp.mkdir(parents=True, exist_ok=True)
    added = []
    for up in clips:
        name = up.filename or ""
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise BowlIQError("UNSUPPORTED_FORMAT", f"'{name[:80]}' is not an MP4 or MOV file.",
                              "Export the clip as MP4 (H.264) or MOV.", 415)
        dest = tmp / f"{service.new_id()}{ext}"
        size = 0
        async with await anyio.open_file(dest, "wb") as f:
            while chunk := await up.read(CHUNK):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    dest.unlink(missing_ok=True)
                    raise BowlIQError("FILE_TOO_LARGE", f"'{name[:80]}' is larger than 200 MB.",
                                      "Trim it to one delivery.", 413)
                await f.write(chunk)
        if ext == ".webm":
            dest = await run_in_threadpool(segment.normalise_recording, dest, fps)
        meta = await run_in_threadpool(probe_video, dest)
        if meta.duration_s > settings.max_duration_s + 0.5:
            dest.unlink(missing_ok=True)
            raise BowlIQError("CLIP_TOO_LONG", f"'{name[:80]}' is {meta.duration_s:.0f} s long.",
                              f"Clips are one delivery each (up to {settings.max_duration_s:g} s); upload long nets "
                              "videos with Upload video instead.", 400)
        added.append(await run_in_threadpool(service.add_clip, sid, owner, dest, meta.duration_s))
    if review in ("1", "true", "yes"):  # the user checks them before analysis
        with session() as s:
            row = s.get(TrainingSession, sid)
            if row.status in ("empty", "ready"):
                row.status = "review"
                s.add(row)
                s.commit()
        return {"delivery_ids": added, "job_id": None}
    return {"delivery_ids": added, "job_id": _queue_redo(ts, owner, added)}


@router.get("/sessions/{sid}/links")
def session_links(sid: str, owner: str = Depends(require_user)) -> dict:
    _get_session(sid, owner)
    m = sign_media(f"session-{sid}", owner)
    return {"query": f"exp={m['exp']}&sig={m['sig']}&u={m['owner']}", "expires_at": m["exp"]}


@router.get("/sessions/{sid}/deliveries/{did}/thumb.jpg")
def delivery_thumb(sid: str, did: str, f: float = Query(0.5, ge=0, le=1), owner: str = Depends(session_media_user)) -> Response:
    _get_session(sid, owner)
    jpg = service.thumbnail(sid, did, f)
    if jpg is None:
        raise BowlIQError("NOT_FOUND", "No picture for that delivery.", "Reload the session.", 404)
    return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/sessions/{sid}/deliveries/{did}/source")
def delivery_source_video(sid: str, did: str, request: Request, owner: str = Depends(session_media_user)) -> Response:
    """The video a delivery is cut from (session video or its own clip), with range support, for trimming."""
    from app.api.routes import _range_response
    _get_session(sid, owner)
    with session() as s:
        d = s.get(Delivery, did)
    p = service.delivery_source(sid, did) if d is not None and d.session_id == sid else None
    if p is None:
        raise BowlIQError("NOT_FOUND", "That video is missing.", "Upload it again.", 404)
    return _range_response(p, request, "video/mp4" if p.suffix.lower() == ".mp4" else "video/quicktime")


@router.delete("/sessions/{sid}/deliveries/{did}")
def delete_delivery(sid: str, did: str, owner: str = Depends(require_user)) -> dict:
    ts = _get_session(sid, owner)
    _editable(ts)
    service.remove(sid, did)
    return {"deleted": did}


# ───────────────────────────── analytics ─────────────────────────────

def _session_rows(sid: str, owner: str) -> list[dict]:
    from app.analytics.trace import TRACE_FILE, load_trace
    with session() as s:
        ds = s.exec(select(Delivery).where(Delivery.session_id == sid, Delivery.status == "done")
                    .order_by(Delivery.start_s)).all()
        res = {a.id: json.loads(a.result_json) for a in s.exec(
            select(Analysis).where(Analysis.id.in_([d.analysis_id for d in ds if d.analysis_id]),
                                   Analysis.owner_id == owner)).all()}
    rows = []
    for d in ds:
        if d.analysis_id not in res:
            continue
        rows.append({"id": d.id, "number": d.number, "result": res[d.analysis_id],
                     "analytics": json.loads(d.analytics_json or "{}"),
                     "trace": load_trace(AnalysisFiles(d.analysis_id).dir / TRACE_FILE)})
    return rows


SUMMARY_VERSION = 2


def cached_summary(sid: str, owner: str) -> dict:
    """The session summary, cached in storage/sessions/{id}/summary.json until its analyses change."""
    import hashlib

    from app.analytics import summary
    with session() as s:
        ds = s.exec(select(Delivery.analysis_id, Delivery.number).where(
            Delivery.session_id == sid, Delivery.status == "done").order_by(Delivery.start_s)).all()
    key = hashlib.sha1(json.dumps([SUMMARY_VERSION, [list(r) for r in ds]]).encode()).hexdigest()  # noqa: S324  # nosec B324 (cache key)
    cache = service.session_files(sid) / "summary.json"
    if cache.exists():
        with contextlib.suppress(ValueError, OSError):
            c = json.loads(cache.read_text())
            if c.get("_key") == key:
                return c["summary"]
    rows = _session_rows(sid, owner)
    ids = [r["result"]["id"] for r in rows]
    with session() as s:  # personal baseline from the bowler's deliveries outside this session
        hist = s.exec(select(Analysis.ball_speed_kmh, Analysis.metrics_json).where(
            Analysis.owner_id == owner, Analysis.id.not_in(ids)).order_by(Analysis.created_at.desc()).limit(500)).all()
    history = [{"ball_speed_kmh": sp, "metrics": json.loads(mj)} for sp, mj in hist]
    out = json.loads(service.to_json(summary.build(rows, history)))
    with contextlib.suppress(OSError):
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"_key": key, "summary": out}))
    return out


def previous_session(ts: TrainingSession, owner: str) -> Optional[TrainingSession]:
    """The bowler's last session before this one that has analysed deliveries."""
    with session() as s:
        rows = s.exec(select(TrainingSession).where(TrainingSession.owner_id == owner, TrainingSession.id != ts.id)
                      .order_by(TrainingSession.date.desc(), TrainingSession.created_at.desc())).all()
    for r in rows:
        if (r.date, r.created_at) < (ts.date, ts.created_at) and _counts(r.id)["analysed"] > 0:
            return r
    return None


@router.get("/sessions/{sid}/summary")
def session_summary(sid: str, owner: str = Depends(require_user)) -> dict:
    from app.analytics import summary
    ts = _get_session(sid, owner)
    out = cached_summary(sid, owner)
    prev = previous_session(ts, owner) if out.get("ready") else None
    vs = None
    if prev is not None:
        ps = cached_summary(prev.id, owner)
        if ps.get("ready"):
            vs = {"session_id": prev.id, "date": prev.date, "type": prev.type, **summary.compare(ps, out)}
    return {"session": _session_dict(ts, _counts(sid)), **out, "vs_previous": vs}


@router.get("/dashboard")
def dashboard(owner: str = Depends(require_user)) -> dict:
    """Everything the home screen needs in one request."""
    from app.analytics import workload as W
    from app.report.generator import coaching_notes
    with session() as s:
        prof = s.get(Profile, owner)
        rows = s.exec(select(TrainingSession).where(TrainingSession.owner_id == owner)
                      .order_by(TrainingSession.date.desc(), TrainingSession.created_at.desc()).limit(60)).all()
    ready = [r for r in rows if _counts(r.id)["analysed"] > 0]
    latest = rows[0] if rows else None
    focus, trends = None, []
    if ready:
        top = cached_summary(ready[0].id, owner)
        fx = (top.get("fixes") or [None])[0]
        if fx:
            note = coaching_notes().get(fx["metric"], {})
            focus = {"metric": fx["metric"], "title": fx["title"], "measured": fx["measured"], "unit": fx["unit"],
                     "target_text": fx.get("target_text"), "session_id": ready[0].id, "session_date": ready[0].date,
                     "pattern": fx.get("pattern"), "balls_outside": fx.get("balls_outside"),
                     "balls_measured": fx.get("balls_measured"), "cue": (note.get("cue") or [None])[0],
                     "drill": (note.get("drill") or [None])[0]}
        for r in reversed(ready[:10]):
            sm = cached_summary(r.id, owner)
            trends.append({"session_id": r.id, "date": r.date,
                           "ball_speed": (sm.get("ball_speed") or {}).get("median"),
                           "consistency": ((sm.get("consistency") or {}).get("score") or {}).get("score"),
                           "focus_metric": ((sm.get("metrics") or {}).get(focus["metric"]) or {}).get("median") if focus else None})
    latest_card = None
    if latest is not None:
        c = _counts(latest.id)
        sm = cached_summary(latest.id, owner) if c["analysed"] else {}
        latest_card = {**_session_dict(latest, c), "ball_speed": sm.get("ball_speed"),
                       "consistency": ((sm.get("consistency") or {}).get("score") or {}).get("score"),
                       "action_type": (sm.get("action_type") or {}).get("type")}
    since = (dt.date.today() - timedelta(weeks=4)).isoformat()
    wl_rows = [{"id": r.id, "date": dt.date.fromisoformat(r.date), "type": r.type, "balls": _counts(r.id)["deliveries"]}
               for r in rows if r.date >= since]
    wl = W.analyse(wl_rows, weeks=4)
    plan = None
    with contextlib.suppress(Exception):
        from app.api.training_routes import plan_progress
        plan = plan_progress(owner)
    return {"profile": _profile_dict(prof), "onboarded": prof is not None, "focus": focus, "latest_session": latest_card,
            "trends": {"metric": focus["metric"] if focus else None, "metric_name": focus["title"] if focus else None,
                       "unit": focus["unit"] if focus else None, "points": trends},
            "workload": {"this_week": wl["this_week"], "acwr": wl["acwr"], "chronic_4wk_mean": wl["chronic_4wk_mean"],
                         "flags": wl["flags"]},
            "plan": plan, "sessions": len(rows)}


@router.get("/workload")
def workload(weeks: int = Query(12, ge=4, le=104), owner: str = Depends(require_user)) -> dict:
    from app.analytics import workload as W
    since = (dt.date.today() - timedelta(weeks=weeks)).isoformat()
    with session() as s:
        rows = s.exec(select(TrainingSession.id, TrainingSession.date, TrainingSession.type, func.count(Delivery.id))
                      .join(Delivery, Delivery.session_id == TrainingSession.id, isouter=True)
                      .where(TrainingSession.owner_id == owner, TrainingSession.date >= since)
                      .group_by(TrainingSession.id)).all()
    sessions = [{"id": i, "date": dt.date.fromisoformat(d), "type": t, "balls": n} for i, d, t, n in rows]
    return W.analyse(sessions, weeks=weeks)


@router.get("/trends/{metric}")
def trends(metric: str, weeks: int = Query(26, ge=1, le=260), owner: str = Depends(require_user)) -> dict:
    """One metric (or ball_speed) over time: every delivery's value and each session's median, plus a linear trend
    across sessions."""
    import numpy as np
    from scipy import stats as st

    from app.analytics.util import median_iqr, rnd
    if not re.fullmatch(r"[a-z0-9_]{1,64}", metric):
        raise BowlIQError("INVALID_REQUEST", "Unknown metric.", "Use a metric key, e.g. stride_length_pct_height.", 400)
    since = (dt.date.today() - timedelta(weeks=weeks)).isoformat()
    with session() as s:
        rows = s.exec(select(TrainingSession.id, TrainingSession.date, Delivery.number, Delivery.ball_speed_kmh,
                             Analysis.metrics_json)
                      .join(Delivery, Delivery.session_id == TrainingSession.id)
                      .join(Analysis, Analysis.id == Delivery.analysis_id)
                      .where(TrainingSession.owner_id == owner, TrainingSession.date >= since,
                             Delivery.status == "done")
                      .order_by(TrainingSession.date, Delivery.number)).all()
    points, unit = [], None
    for sid, d, num, sp, mj in rows:
        if metric == "ball_speed":
            v, unit = sp, "km/h"
        else:
            m = json.loads(mj).get(metric)
            v = m["value"] if m else None
            unit = unit or (m or {}).get("unit")
        if v is not None:
            points.append({"session_id": sid, "date": d, "ball": num, "value": rnd(v, 2)})
    per_session = []
    for sid in dict.fromkeys(p["session_id"] for p in points):
        vals = [p["value"] for p in points if p["session_id"] == sid]
        mi = median_iqr(vals)
        per_session.append({"session_id": sid, "date": next(p["date"] for p in points if p["session_id"] == sid),
                            "median": rnd(mi["median"], 2), "iqr": rnd(mi["iqr"], 2), "n": mi["n"]})
    trend = None
    if len(per_session) >= 3:
        x = np.array([dt.date.fromisoformat(p["date"]).toordinal() for p in per_session], float)
        y = np.array([p["median"] for p in per_session], float)
        if np.ptp(x) > 0:
            r = st.linregress(x, y)
            trend = {"per_week": rnd(r.slope * 7, 3), "p_value": rnd(r.pvalue, 4), "significant": bool(r.pvalue < 0.05)}
    return {"metric": metric, "unit": unit, "points": points, "sessions": per_session, "trend": trend}


@router.get("/pace-model")
def pace_model(owner: str = Depends(require_user)) -> dict:
    from app.analysis.benchmarks import benchmarks
    from app.analytics import pace_model as PM
    with session() as s:
        rows = s.exec(select(Delivery.session_id, Delivery.ball_speed_kmh, Analysis.metrics_json)
                      .join(Analysis, Analysis.id == Delivery.analysis_id)
                      .where(Delivery.owner_id == owner, Delivery.status == "done",
                             Delivery.ball_speed_kmh.is_not(None))).all()
    data = [{"session_id": sid, "speed": sp, "metrics": {k: v["value"] for k, v in json.loads(mj).items()}}
            for sid, sp, mj in rows]
    return PM.analyse(data, {k: r["name"] for k, r in benchmarks().items()})
