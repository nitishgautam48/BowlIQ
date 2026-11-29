"""Per-delivery annotations and frame-pinned comments, read-only share links, and the session PDF.

Annotations and comments are stored next to the analysis (storage/analyses/{id}/annotations.json, comments.json) so a
share link can show them without extra tables. A share link reveals only what it names: the public endpoint returns
the result/summary plus media links signed for exactly the shared analyses (signatures are per analysis).
"""
from __future__ import annotations

import json
import secrets
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlmodel import select
from starlette.concurrency import run_in_threadpool

from app.api.deps import load_result
from app.core.errors import BowlIQError
from app.core.security import limiter, require_user, sign_media
from app.core.storage import AnalysisFiles
from app.models.db import Delivery, ShareLink, TrainingSession, iso_utc, session

router = APIRouter(prefix="/api/v1", tags=["social"])
public = APIRouter(prefix="/api/v1/public", tags=["public"])
MAX_ITEMS = 300
MAX_POINTS = 2000


class Annotation(BaseModel):
    id: str = Field(..., min_length=1, max_length=40)
    frame: int = Field(..., ge=0)
    kind: Literal["line", "angle", "circle", "freehand", "text"]
    points: list[list[float]] = Field(default_factory=list, max_length=MAX_POINTS)  # [x, y] as 0–1 of the frame
    text: Optional[str] = Field(None, max_length=300)
    color: str = Field("#2BD576", pattern=r"^#[0-9a-fA-F]{6}$")


class AnnotationsIn(BaseModel):
    items: list[Annotation] = Field(default_factory=list, max_length=MAX_ITEMS)


class CommentIn(BaseModel):
    frame: int = Field(..., ge=0)
    text: str = Field(..., min_length=1, max_length=1000)


class ShareIn(BaseModel):
    kind: Literal["session", "delivery"]
    id: str = Field(..., min_length=1, max_length=40)


def _file(aid: str, name: str) -> Path:
    return AnalysisFiles(aid).dir / name


def _read(aid: str, name: str, default):
    p = _file(aid, name)
    try:
        return json.loads(p.read_text()) if p.exists() else default
    except (ValueError, OSError):
        return default


def _write(aid: str, name: str, data) -> None:
    p = _file(aid, name)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(p)


def _clean_points(items: list[Annotation]) -> list[dict]:
    out = []
    for a in items:
        pts = [[min(1.0, max(0.0, float(p[0]))), min(1.0, max(0.0, float(p[1])))] for p in a.points if len(p) >= 2]
        out.append({**a.model_dump(), "points": pts})
    return out


# ───────────────────────────── annotations + comments ─────────────────────────────

@router.get("/analysis/{analysis_id}/annotations")
def get_annotations(analysis_id: str, owner: str = Depends(require_user)) -> dict:
    load_result(analysis_id, owner)
    return {"items": _read(analysis_id, "annotations.json", [])}


@router.put("/analysis/{analysis_id}/annotations")
def put_annotations(analysis_id: str, body: AnnotationsIn, owner: str = Depends(require_user)) -> dict:
    """Replace the delivery's drawings (lines, angles, circles, freehand, text), each on a frame."""
    load_result(analysis_id, owner)
    items = _clean_points(body.items)
    _write(analysis_id, "annotations.json", items)
    return {"items": items}


@router.get("/analysis/{analysis_id}/comments")
def get_comments(analysis_id: str, owner: str = Depends(require_user)) -> dict:
    load_result(analysis_id, owner)
    return {"items": _read(analysis_id, "comments.json", [])}


@router.post("/analysis/{analysis_id}/comments", status_code=201)
def add_comment(analysis_id: str, body: CommentIn, owner: str = Depends(require_user)) -> dict:
    load_result(analysis_id, owner)
    items = _read(analysis_id, "comments.json", [])
    if len(items) >= MAX_ITEMS:
        raise BowlIQError("TOO_MANY", "This delivery has too many comments.", "Delete a few first.", 400)
    c = {"id": uuid.uuid4().hex[:12], "frame": body.frame, "text": body.text.strip(), "author": owner,
         "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    items.append(c)
    items.sort(key=lambda x: (x["frame"], x["created_at"]))
    _write(analysis_id, "comments.json", items)
    return c


@router.delete("/analysis/{analysis_id}/comments/{cid}")
def delete_comment(analysis_id: str, cid: str, owner: str = Depends(require_user)) -> dict:
    load_result(analysis_id, owner)
    items = _read(analysis_id, "comments.json", [])
    left = [c for c in items if c["id"] != cid]
    if len(left) == len(items):
        raise BowlIQError("NOT_FOUND", "That comment doesn't exist.", "Reload the delivery.", 404)
    _write(analysis_id, "comments.json", left)
    return {"deleted": cid}


# ───────────────────────────── share links ─────────────────────────────

def _target_ok(kind: str, tid: str, owner: str) -> None:
    if kind == "delivery":
        load_result(tid, owner)
        return
    with session() as s:
        ts = s.get(TrainingSession, tid)
    if ts is None or ts.owner_id != owner:
        raise BowlIQError("NOT_FOUND", "That session doesn't exist.", "Open your sessions.", 404)


def _share_dict(link: ShareLink) -> dict:
    return {"token": link.token, "kind": link.kind, "id": link.target_id, "path": f"/share/{link.token}",
            "views": link.views, "created_at": iso_utc(link.created_at)}


@router.post("/share", status_code=201)
def create_share(body: ShareIn, owner: str = Depends(require_user)) -> dict:
    """A read-only link (the same link is returned while it isn't revoked)."""
    _target_ok(body.kind, body.id, owner)
    with session() as s:
        link = s.exec(select(ShareLink).where(ShareLink.owner_id == owner, ShareLink.kind == body.kind,
                                              ShareLink.target_id == body.id, ShareLink.revoked == False)).first()  # noqa: E712
        if link is None:
            link = ShareLink(token=secrets.token_urlsafe(18), owner_id=owner, kind=body.kind, target_id=body.id)
            s.add(link)
            s.commit()
            s.refresh(link)
        return _share_dict(link)


@router.get("/share")
def list_shares(owner: str = Depends(require_user)) -> list[dict]:
    with session() as s:
        rows = s.exec(select(ShareLink).where(ShareLink.owner_id == owner, ShareLink.revoked == False)  # noqa: E712
                      .order_by(ShareLink.created_at.desc())).all()
    return [_share_dict(r) for r in rows]


@router.delete("/share/{token}")
def revoke_share(token: str, owner: str = Depends(require_user)) -> dict:
    with session() as s:
        link = s.get(ShareLink, token)
        if link is None or link.owner_id != owner:
            raise BowlIQError("NOT_FOUND", "That link doesn't exist.", "Open your shared links.", 404)
        link.revoked = True
        s.add(link)
        s.commit()
    return {"revoked": token}


def _media_q(aid: str, owner: str) -> str:
    m = sign_media(aid, owner)
    return f"exp={m['exp']}&sig={m['sig']}&u={m['owner']}"


def _public_result(aid: str, owner: str) -> dict:
    r = load_result(aid, owner)
    r.pop("feedback", None)
    return r


@public.get("/share/{token}")
def open_share(token: str, request: Request) -> dict:
    """Read-only view of a shared session or delivery (no sign-in). Media links are signed for these analyses only."""
    from app.api.sessions_routes import _counts, _delivery_dict, _session_dict, cached_summary
    limiter.check(f"share:{request.client.host if request.client else '-'}", 120)
    with session() as s:
        link = s.get(ShareLink, token)
        if link is None or link.revoked:
            raise BowlIQError("NOT_FOUND", "This share link doesn't exist or was turned off.",
                              "Ask the bowler for a new link.", 404)
        link.views += 1
        s.add(link)
        s.commit()
        owner, kind, tid = link.owner_id, link.kind, link.target_id
    if kind == "delivery":
        return {"kind": "delivery", "result": _public_result(tid, owner), "media": {tid: _media_q(tid, owner)},
                "annotations": _read(tid, "annotations.json", []), "comments": _read(tid, "comments.json", [])}
    with session() as s:
        ts = s.get(TrainingSession, tid)
        ds = s.exec(select(Delivery).where(Delivery.session_id == tid).order_by(Delivery.start_s)).all()
    if ts is None:
        raise BowlIQError("NOT_FOUND", "This session no longer exists.", "Ask the bowler for a new link.", 404)
    sess = _session_dict(ts, _counts(tid))
    sess.pop("job_id", None)
    sess.pop("source_name", None)
    return {"kind": "session", "session": sess, "summary": cached_summary(tid, owner),
            "deliveries": [_delivery_dict(d) for d in ds if d.status == "done"],
            "media": {d.analysis_id: _media_q(d.analysis_id, owner) for d in ds if d.analysis_id}}


# ───────────────────────────── session PDF ─────────────────────────────

@router.get("/sessions/{sid}/pdf")
async def session_pdf(sid: str, request: Request, exp: Optional[int] = Query(default=None),
                      sig: Optional[str] = Query(default=None), u: Optional[str] = Query(default=None)) -> Response:
    """The session report as a PDF (header numbers, story, ball-by-ball table, fixes with evidence, strengths)."""
    from app.api.sessions_routes import _counts, _get_session, cached_summary, session_media_user
    from app.report.session_pdf import build_session_pdf
    owner = session_media_user(request, sid, exp, sig, u)
    ts = await run_in_threadpool(_get_session, sid, owner)
    sm = await run_in_threadpool(cached_summary, sid, owner)
    pdf = await run_in_threadpool(build_session_pdf, ts, _counts(sid), sm)
    safe = ts.date.replace("-", "")
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="BowlIQ_session_{safe}.pdf"',
                             "Cache-Control": "private, no-store"})


# ───────────────────────────── browser pose model (live framing check) ─────────────────────────────

LITE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/"
            "pose_landmarker_lite.task")
LITE_SHA = "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a"


def _lite_model() -> Path:
    import hashlib
    import urllib.request

    from app.core.config import settings
    p = settings.models_dir / "pose_landmarker_lite.task"
    if p.exists():
        return p
    tmp = p.with_suffix(".part")
    try:
        with urllib.request.urlopen(LITE_URL, timeout=120) as r, open(tmp, "wb") as f:  # nosec B310 (fixed https URL)
            while chunk := r.read(1 << 20):
                f.write(chunk)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise BowlIQError("MODEL_DOWNLOAD_FAILED", "Couldn't download the framing-check model.",
                          "Check the internet connection once; recording works without the live check.", 503) from exc
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != LITE_SHA:
        tmp.unlink(missing_ok=True)
        raise BowlIQError("MODEL_INVALID", "The framing-check model failed its checksum.", "Try again later.", 503)
    tmp.replace(p)
    return p


@public.get("/models/pose-lite.task")
async def pose_lite_model(request: Request) -> Response:
    """MediaPipe Pose Landmarker (lite, Apache-2.0) for the camera screen's live full-body / side-on check."""
    from fastapi.responses import FileResponse
    limiter.check(f"model:{request.client.host if request.client else '-'}", 30)
    p = await run_in_threadpool(_lite_model)
    return FileResponse(p, media_type="application/octet-stream", headers={"Cache-Control": "public, max-age=604800"})
