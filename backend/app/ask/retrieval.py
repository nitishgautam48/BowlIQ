"""Retrieval over the user's own structured data for Ask.

Documents (each with an id the answer must cite):
  profile                 name, height, arm, bowling type, level, goal
  session:<id>            date, type, balls, median speed ± IQR, consistency, action type, top fixes, fatigue flags,
                          the median of every metric, and the change since the previous session
  delivery:<analysis id>  one ball: session date, ball number, speed, its measured metrics with confidence
  trend:<metric>          that metric's median per session over time
  notes:<metric>          coaching notes (why / cues / drills) from coaching_notes.md
Selection is deterministic: the latest session always, sessions named by date or "last/previous/first", deliveries by
"ball N" or the page the user is on, metrics by name/synonym (their trend + coaching notes), capped in size.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from typing import Optional

from sqlmodel import select

from app.models.db import Analysis, Delivery, Profile, TrainingSession, session

MAX_CHARS = 14000
SYNONYMS = {
    "ball_speed": ["speed", "pace", "quick", "fast", "km/h", "kmh"],
    "stride_length_pct_height": ["stride"],
    "front_knee_flexion_ffc_to_release": ["front knee", "knee bend", "knee flex", "brace", "front leg"],
    "front_knee_angle_ffc": ["knee at ffc", "front knee"],
    "front_knee_angle_release": ["knee at release", "front knee"],
    "back_knee_angle_bfc": ["back knee"],
    "trunk_forward_flexion_release": ["trunk", "chest", "flexion"],
    "trunk_lateral_flexion_release": ["side bend", "lateral", "trunk"],
    "release_height_pct_height": ["release height", "release point", "release"],
    "release_ahead_of_front_foot": ["release point", "release"],
    "runup_speed": ["run-up", "run up", "runup", "approach"],
    "hip_shoulder_separation_bfc": ["separation", "hip-shoulder", "hip shoulder"],
    "shoulder_counter_rotation": ["counter-rotation", "counter rotation", "mixed action", "scr"],
    "bowling_arm_angle_release": ["arm angle", "bowling arm"],
    "head_ahead_of_front_foot_release": ["head"],
}
TREND_WORDS = ("trend", "improv", "progress", "over time", "since", "better", "worse", "change", "compare", "history")


def _metric_keys(q: str, names: dict[str, str]) -> list[str]:
    ql = q.lower()
    hit = []
    for k, syn in SYNONYMS.items():
        if any(s in ql for s in syn) or (names.get(k, "~").lower() in ql):
            hit.append(k)
    for k, n in names.items():
        if k not in hit and n.lower() in ql:
            hit.append(k)
    return hit


def _fmt(v, d: int = 1) -> Optional[float]:
    return None if v is None else round(float(v), d)


def session_doc(ts: TrainingSession, sm: dict, vs: Optional[dict]) -> dict:
    sp = sm.get("ball_speed") or {}
    return {"id": f"session:{ts.id}", "label": f"Session {ts.date} ({ts.type})", "date": ts.date, "type": ts.type,
            "balls_analysed": sm.get("deliveries"),
            "median_ball_speed_kmh": _fmt(sp.get("median")), "ball_speed_iqr_kmh": _fmt(sp.get("iqr")),
            "consistency_score": ((sm.get("consistency") or {}).get("score") or {}).get("score"),
            "action_type": (sm.get("action_type") or {}).get("type"),
            "best_ball": (sm.get("best_ball") or {}).get("number"),
            "top_fixes": [{"metric": f["metric"], "title": f["title"], "median": f["measured"], "unit": f["unit"],
                           "target": f.get("target_text"), "balls_outside": f.get("balls_outside"),
                           "balls_measured": f.get("balls_measured")} for f in sm.get("fixes") or []],
            "fatigue_flags": [fl["text"] for fl in (sm.get("fatigue") or {}).get("flags") or []],
            "strengths": [x["text"] for x in sm.get("strengths") or []],
            "metric_medians": {k: {"name": v["name"], "median": v["median"], "unit": v["unit"], "balls": v["n"]}
                               for k, v in (sm.get("metrics") or {}).items()},
            "since_previous_session": None if not vs else {
                "previous_date": vs["date"],
                "changes": [{"metric": c["name"], "before": c["before"], "after": c["after"], "unit": c["unit"],
                             "better": c["better"]} for c in vs["changes"][:8]],
                "ball_speed": vs.get("ball_speed")}}


def build_context(owner: str, question: str, page: Optional[dict] = None) -> list[dict]:
    """The documents relevant to the question (always including the latest session when there is one)."""
    from app.analysis.benchmarks import benchmarks
    from app.analytics.summary import compare
    from app.api.sessions_routes import _counts, cached_summary
    from app.report.generator import coaching_notes
    page = page or {}
    names = {k: r["name"] for k, r in benchmarks().items()}
    q = question.lower()
    docs: list[dict] = []
    with session() as s:
        prof = s.get(Profile, owner)
        sessions = s.exec(select(TrainingSession).where(TrainingSession.owner_id == owner)
                          .order_by(TrainingSession.date.desc(), TrainingSession.created_at.desc()).limit(40)).all()
    if prof:
        docs.append({"id": "profile", "label": "Your profile", "name": prof.name, "height_cm": prof.height_cm,
                     "bowling_arm": prof.bowling_arm, "bowling_type": prof.bowling_type, "level": prof.level,
                     "goal": prof.goal})
    ready = [t for t in sessions if _counts(t.id)["analysed"] > 0]
    sums = {}

    def sm_of(t):
        if t.id not in sums:
            sums[t.id] = cached_summary(t.id, owner)
        return sums[t.id]

    pick: list[TrainingSession] = []
    if page.get("session_id"):
        pick += [t for t in ready if t.id == page["session_id"]]
    if ready:
        pick.append(ready[0])
        if re.search(r"\b(previous|last time|before|since|improv|compare|progress)\b", q) and len(ready) > 1:
            pick.append(ready[1])
        if "first" in q:
            pick.append(ready[-1])
    for m in re.finditer(r"(\d{4}-\d{2}-\d{2})", q):
        pick += [t for t in ready if t.date == m.group(1)]
    seen = set()
    for i, t in enumerate(ready):
        if t in pick and t.id not in seen:
            seen.add(t.id)
            prev = ready[i + 1] if i + 1 < len(ready) else None
            vs = None
            if prev is not None and sm_of(prev).get("ready"):
                vs = {"date": prev.date, **compare(sm_of(prev), sm_of(t))}
            docs.append(session_doc(t, sm_of(t), vs))
    # deliveries: the page's delivery, or "ball N" in a picked session
    aids: list[str] = []
    if page.get("analysis_id"):
        aids.append(page["analysis_id"])
    nums = [int(n) for n in re.findall(r"\bball\s*(?:number\s*)?(\d{1,3})\b", q)]
    target_sessions = [t for t in ready if t.id in seen][:1]
    if nums and target_sessions:
        with session() as s:
            rows = s.exec(select(Delivery).where(Delivery.session_id == target_sessions[0].id,
                                                 Delivery.number.in_(nums))).all()
        aids += [d.analysis_id for d in rows if d.analysis_id]
    for aid in dict.fromkeys(aids):
        with session() as s:
            a = s.get(Analysis, aid)
            d = s.exec(select(Delivery).where(Delivery.analysis_id == aid)).first()
            ts = s.get(TrainingSession, d.session_id) if d else None
        if a is None or a.owner_id != owner:
            continue
        r = json.loads(a.result_json)
        docs.append({"id": f"delivery:{aid}",
                     "label": f"Ball {d.number}, {ts.date}" if d and ts else f"Delivery {a.created_at:%Y-%m-%d}",
                     "ball_number": d.number if d else None, "session_date": ts.date if ts else None,
                     "ball_speed_kmh": _fmt(r.get("ball_speed", {}).get("value_kmh")),
                     "metrics": [{"name": m["name"], "value": m["value"], "unit": m["unit"], "status": m["status"],
                                  "confidence": m["confidence"]} for m in r.get("metrics", []) if m.get("value") is not None],
                     "findings": [f["title"] for f in r.get("findings", [])]})
    # metrics: trend over sessions + coaching notes
    keys = _metric_keys(q, names)
    if not keys and any(w in q for w in ("fix", "drill", "work on", "improve", "focus", "cue")) and ready:
        keys = [f["metric"] for f in (sm_of(ready[0]).get("fixes") or [])[:2]]
    notes = coaching_notes()
    for k in keys[:4]:
        if any(w in q for w in TREND_WORDS) or len(ready) > 1:
            pts = []
            for t in reversed(ready[:12]):
                sm = sm_of(t)
                v = (sm.get("ball_speed") or {}).get("median") if k == "ball_speed" else \
                    ((sm.get("metrics") or {}).get(k) or {}).get("median")
                if v is not None:
                    pts.append({"session_date": t.date, "median": v})
            if pts:
                docs.append({"id": f"trend:{k}", "label": f"{names.get(k, 'Ball speed' if k == 'ball_speed' else k)} over time",
                             "metric": names.get(k, k), "per_session": pts})
        if k in notes:
            docs.append({"id": f"notes:{k}", "label": f"Coaching notes: {names.get(k, k)}", "why": notes[k]["why"],
                         "cues": notes[k]["cue"], "drills": notes[k]["drill"]})
    out, size = [], 0
    for d in docs:  # cap the prompt size, keeping the order of relevance
        n = len(json.dumps(d))
        if size + n > MAX_CHARS:
            continue
        out.append(d)
        size += n
    return out


def today() -> str:
    return dt.date.today().isoformat()
