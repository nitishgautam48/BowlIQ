"""Training loop API: a 2-week plan from a session's top fixes, its daily checklist, the re-test reminder and the
automatic before/after comparison once the next session is analysed.

Plan shape (14 days): bowling drill days carry the fixes' drills (verbatim from app/report/coaching_notes.md, rotating
so each fix gets practice every bowling day), days 4, 7 and 11 are rest / mobility days (fast-bowling load), and day
14 is the re-test: film a session with the same camera set-up. When a session dated on or after the plan's start is
analysed, its medians for the plan's fix metrics are compared with the medians the plan started from.
"""
from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlmodel import select

from app.core.errors import BowlIQError
from app.core.security import require_user
from app.models.db import TrainingPlan, TrainingSession, session

router = APIRouter(prefix="/api/v1", tags=["training"])
PLAN_DAYS = 14
REST_DAYS = {4, 7, 11}
RETEST_DAY = 14
REST_TEXT = "Rest day: no bowling. 10 minutes of hip and thoracic mobility."


class PlanIn(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=40)
    start_date: Optional[dt.date] = None


class ItemIn(BaseModel):
    item_id: str = Field(..., min_length=1, max_length=40)
    done: bool


def build_days(fixes: list[dict], start: dt.date) -> list[dict]:
    """The 14-day schedule. Drills rotate per fix so consecutive days vary."""
    from app.report.generator import coaching_notes
    notes = coaching_notes()
    drills = {f["metric"]: (notes.get(f["metric"], {}).get("drill") or []) for f in fixes}
    cues = {f["metric"]: (notes.get(f["metric"], {}).get("cue") or []) for f in fixes}
    days = []
    bowl_day = 0
    for d in range(1, PLAN_DAYS + 1):
        date = (start + dt.timedelta(days=d - 1)).isoformat()
        if d == RETEST_DAY:
            items = [{"id": f"d{d}-retest", "kind": "retest", "metric": None,
                      "text": "Re-test: film a session with the same camera set-up (side-on, tripod, 60 fps or more) "
                              "and upload it. BowlIQ compares it with where you started."}]
            days.append({"day": d, "date": date, "kind": "retest", "items": items})
            continue
        if d in REST_DAYS:
            days.append({"day": d, "date": date, "kind": "rest",
                         "items": [{"id": f"d{d}-rest", "kind": "rest", "metric": None, "text": REST_TEXT}]})
            continue
        items = []
        for k, f in enumerate(fixes[:2] if len(fixes) > 1 else fixes):
            pool = drills[f["metric"]]
            if not pool:
                continue
            items.append({"id": f"d{d}-{k}", "kind": "drill", "metric": f["metric"], "title": f["title"],
                          "text": pool[(bowl_day + k) % len(pool)]})
        if len(fixes) > 2 and bowl_day % 2 == 1 and drills[fixes[2]["metric"]]:  # the third fix every other bowling day
            f = fixes[2]
            items.append({"id": f"d{d}-2", "kind": "drill", "metric": f["metric"], "title": f["title"],
                          "text": drills[f["metric"]][bowl_day // 2 % len(drills[f["metric"]])]})
        cue = cues[fixes[0]["metric"]]
        if cue:
            items.append({"id": f"d{d}-cue", "kind": "cue", "metric": fixes[0]["metric"],
                          "text": f"Focus cue for every ball: {cue[bowl_day % len(cue)]}"})
        days.append({"day": d, "date": date, "kind": "bowl", "items": items})
        bowl_day += 1
    return days


def _active(owner: str) -> Optional[TrainingPlan]:
    with session() as s:
        return s.exec(select(TrainingPlan).where(TrainingPlan.owner_id == owner, TrainingPlan.status == "active")
                      .order_by(TrainingPlan.created_at.desc())).first()


def retest(plan: TrainingPlan, owner: str) -> Optional[dict]:
    """Before/after for the plan's fixes from the newest analysed session since the plan started."""
    from app.analytics.summary import compare
    from app.api.sessions_routes import _counts, cached_summary
    with session() as s:
        rows = s.exec(select(TrainingSession).where(
            TrainingSession.owner_id == owner, TrainingSession.date >= plan.start_date,
            TrainingSession.id != plan.source_session_id).order_by(TrainingSession.date.desc(),
                                                                   TrainingSession.created_at.desc())).all()
    after_s = next((r for r in rows if _counts(r.id)["analysed"] > 0), None)
    if after_s is None:
        return None
    fixes = json.loads(plan.fixes_json)
    before = {"metrics": {f["metric"]: {"median": f["baseline"], "unit": f["unit"], "name": f["title"]}
                          for f in fixes if f.get("baseline") is not None}}
    after = cached_summary(after_s.id, owner)
    if not after.get("ready"):
        return None
    cmp_ = compare(before, {"metrics": {k: v for k, v in (after.get("metrics") or {}).items() if k in before["metrics"]}})
    return {"session_id": after_s.id, "date": after_s.date, "changes": cmp_["changes"],
            "improved": sum(1 for c in cmp_["changes"] if c["better"]), "measured": len(cmp_["changes"])}


def _plan_dict(p: TrainingPlan, owner: str) -> dict:
    days = json.loads(p.days_json)
    done = set(json.loads(p.done_json))
    today = dt.date.today().isoformat()
    total = sum(len(d["items"]) for d in days)
    cur = next((d for d in days if d["date"] == today), None)
    rt = retest(p, owner)
    last_date = days[-1]["date"] if days else p.start_date
    return {"id": p.id, "source_session_id": p.source_session_id, "start_date": p.start_date, "end_date": last_date,
            "fixes": json.loads(p.fixes_json), "days": [{**d, "items": [{**i, "done": i["id"] in done} for i in d["items"]]}
                                                         for d in days],
            "progress": {"done": len(done), "total": total, "today": cur["day"] if cur else None,
                         "days_left": max(0, (dt.date.fromisoformat(last_date) - dt.date.today()).days + 1)},
            "retest_due": today >= last_date and rt is None, "retest": rt}


def plan_progress(owner: str) -> Optional[dict]:
    """Compact progress for the home dashboard."""
    p = _active(owner)
    if p is None:
        return None
    d = _plan_dict(p, owner)
    today = next((x for x in d["days"] if x["day"] == d["progress"]["today"]), None)
    return {"id": d["id"], "progress": d["progress"], "today": today, "retest_due": d["retest_due"],
            "retest": d["retest"], "fixes": d["fixes"]}


@router.post("/plans", status_code=201)
def create_plan(body: PlanIn, owner: str = Depends(require_user)) -> dict:
    """Generate a 2-week plan from a session's top fixes (archives the current plan)."""
    from app.api.sessions_routes import _get_session, cached_summary
    _get_session(body.session_id, owner)
    sm = cached_summary(body.session_id, owner)
    fixes = [{"metric": f["metric"], "title": f["title"], "unit": f["unit"], "baseline": f["measured"],
              "target_text": f.get("target_text")} for f in (sm.get("fixes") or [])[:3]]
    if not fixes:
        raise BowlIQError("NO_FIXES", "This session has no fixes to train.",
                          "Analyse a session with a few deliveries first: the plan is built from its top fixes.", 400)
    start = body.start_date or dt.date.today()
    with session() as s:
        for old in s.exec(select(TrainingPlan).where(TrainingPlan.owner_id == owner, TrainingPlan.status == "active")).all():
            old.status = "archived"
            s.add(old)
        p = TrainingPlan(id=uuid.uuid4().hex[:16], owner_id=owner, source_session_id=body.session_id,
                         start_date=start.isoformat(), fixes_json=json.dumps(fixes),
                         days_json=json.dumps(build_days(fixes, start)))
        s.add(p)
        s.commit()
        s.refresh(p)
    return _plan_dict(p, owner)


@router.get("/plans/current")
def current_plan(owner: str = Depends(require_user)) -> Optional[dict]:
    p = _active(owner)
    return _plan_dict(p, owner) if p else None


@router.patch("/plans/{plan_id}/items")
def check_item(plan_id: str, body: ItemIn, owner: str = Depends(require_user)) -> dict:
    with session() as s:
        p = s.get(TrainingPlan, plan_id)
        if p is None or p.owner_id != owner:
            raise BowlIQError("NOT_FOUND", "That plan doesn't exist.", "Open your training plan again.", 404)
        ids = {i["id"] for d in json.loads(p.days_json) for i in d["items"]}
        if body.item_id not in ids:
            raise BowlIQError("NOT_FOUND", "That item isn't in the plan.", "Reload the plan.", 404)
        done = set(json.loads(p.done_json))
        (done.add if body.done else done.discard)(body.item_id)
        p.done_json = json.dumps(sorted(done))
        s.add(p)
        s.commit()
        return {"item_id": body.item_id, "done": body.done, "progress": {"done": len(done), "total": len(ids)}}


@router.delete("/plans/{plan_id}")
def archive_plan(plan_id: str, owner: str = Depends(require_user)) -> dict:
    with session() as s:
        p = s.get(TrainingPlan, plan_id)
        if p is None or p.owner_id != owner:
            raise BowlIQError("NOT_FOUND", "That plan doesn't exist.", "Open your training plan again.", 404)
        p.status = "archived"
        s.add(p)
        s.commit()
    return {"archived": plan_id}
