"""Session summary: one result for a whole session, built from its analysed deliveries.

  metrics          median (± IQR) of every metric over the deliveries where it was measured
  best ball        the fastest ball; without ball speeds, the ball with fewest metrics off target
  consistency      per-metric SD / CV, release-point scatter, action repeatability (DTW), anomalies, a 0–100 score
  fatigue          significant drift of a metric or ball speed against ball number
  kinematic seq.   median sequencing score, the most common peak order, median peak times
  action type      the most common Portus et al. classification
  phases, COM      median phase durations, COM velocities and braking ratio
  fixes            the top 3 issues judged on the session MEDIANS (the usual rules), each with how many balls had it
  strengths        metrics on target in at least STRENGTH_SHARE of the balls (Medium/High confidence)
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

import numpy as np

from app.analysis.baseline import compute_baseline
from app.analysis.benchmarks import benchmarks
from app.analysis.rules import judge
from app.analytics import action_type, consistency, fatigue, kinematic_sequence, phases
from app.analytics.trace import DeliveryTrace
from app.analytics.util import median_iqr, rnd
from app.pipeline.metrics import Measurement

STRENGTH_SHARE = 0.75
MIN_FOR_STRENGTH = 3


def _metric_rows(results: list[dict]) -> tuple[list[dict], dict[str, str], dict[str, str]]:
    rows, units, names = [], {}, {}
    for r in results:
        row = {}
        for m in r.get("metrics", []):
            if m.get("value") is not None:
                row[m["key"]] = float(m["value"])
                units.setdefault(m["key"], m.get("unit") or "")
                names.setdefault(m["key"], m.get("name") or m["key"])
        rows.append(row)
    return rows, units, names


def _median_measurements(results: list[dict], meds: dict[str, dict], units: dict[str, str]) -> list[Measurement]:
    out = []
    for key, st in meds.items():
        ms = [m for r in results for m in r.get("metrics", []) if m["key"] == key and m.get("value") is not None]
        confs = Counter(m.get("confidence") or "Low" for m in ms)
        views = Counter(m.get("view") or "side-on" for m in ms)
        out.append(Measurement(key=key, value=st["median"], unit=units[key], view=views.most_common(1)[0][0], frame=None,
                               event=ms[0].get("event") if ms else None, confidence=confs.most_common(1)[0][0],
                               confidence_reason=f"Median of {st['n']} deliveries.", measured=True))
    return out


def build(deliveries: list[dict], history: list[dict]) -> dict:
    """deliveries: [{id, number, result (analysis result), analytics, trace (DeliveryTrace|None)}] of DONE balls, in
    ball order. history: the bowler's earlier deliveries (for the personal baseline of 'higher is better' metrics)."""
    done = [d for d in deliveries if d.get("result")]
    n = len(done)
    if n == 0:
        return {"deliveries": 0, "ready": False, "reason": "No delivery of this session has been analysed yet."}
    results = [d["result"] for d in done]
    rows, units, names = _metric_rows(results)
    rules = benchmarks()
    names.update({k: r["name"] for k, r in rules.items()})
    meds = {k: v for k, v in ((k, median_iqr([r.get(k) for r in rows])) for k in units) if v}
    speeds = [r.get("ball_speed", {}).get("value_kmh") for r in results]

    # best ball
    if any(s is not None for s in speeds):
        bi = int(np.nanargmax([s if s is not None else -np.inf for s in speeds]))
        why = f"Fastest ball ({speeds[bi]:.1f} km/h)."
    else:
        off = [sum(1 for m in r.get("metrics", []) if m.get("status") == "outside") for r in results]
        bi = int(np.argmin(off))
        why = f"Fewest metrics off target ({off[bi]})."
    best = {"delivery": done[bi]["id"], "number": done[bi]["number"], "analysis_id": results[bi].get("id"), "why": why,
            "ball_speed_kmh": speeds[bi]}

    # consistency
    stats = consistency.metric_stats(rows)
    scatter = consistency.release_scatter([(r.get("release_ahead_of_front_foot"), r.get("release_height_pct_height"))
                                           for r in rows])
    traces: list[DeliveryTrace] = [d["trace"] for d in done if d.get("trace") is not None]
    rep = consistency.repeatability(traces)
    anomalies = consistency.anomalies(rows, [d["id"] for d in done])
    for a in anomalies:
        a["number"] = next(d["number"] for d in done if d["id"] == a["delivery"])
    cons = {"score": consistency.score(stats, units, rep), "metrics": stats, "release_point": scatter,
            "repeatability": rep, "anomalies": anomalies}

    # fatigue
    balls = [d["number"] for d in done]
    fat = fatigue.analyse(balls, rows, speeds, names)

    # per-delivery analytics, summarised
    an = [d.get("analytics") or {} for d in done]
    ks = kinematic_sequence.summarise([a.get("kinematic_sequence") for a in an])
    act = action_type.summarise([a.get("action_type") for a in an])
    ph = phases.summarise([a.get("phases") for a in an])
    com_rows = [a.get("com") for a in an if a.get("com")]
    com = None
    if com_rows:
        def med(path: tuple[str, str]) -> Optional[float]:
            v = [c[path[0]][path[1]] for c in com_rows if c.get(path[0]) and c[path[0]].get(path[1]) is not None]
            return rnd(np.median(v), 2) if v else None
        br = [c["braking_ratio"] for c in com_rows if c.get("braking_ratio") is not None]
        com = {"unit": com_rows[0]["unit"], "forward_bfc": med(("bfc", "forward")), "forward_ffc": med(("ffc", "forward")),
               "forward_release": med(("release", "forward")), "braking_ratio": rnd(np.median(br), 3) if br else None}

    # fixes on the medians, strengths on the share of balls on target
    judged = judge(_median_measurements(results, meds, units), compute_baseline(history))
    fixes = []
    for f in judged.findings:
        per = [m for r in results for m in r.get("metrics", []) if m["key"] == f["metric"] and m.get("status") in ("outside", "in_range")]
        bad = sum(1 for m in per if m["status"] == "outside")
        fixes.append({**f, "balls_outside": bad, "balls_measured": len(per),
                      "pattern": ("consistent" if per and bad / len(per) >= 0.6 else
                                  "occasional" if per and bad / len(per) >= 0.25 else "one-off")})
    strengths = []
    for key in meds:
        per = [m for r in results for m in r.get("metrics", []) if m["key"] == key and m.get("status") in ("outside", "in_range")
               and m.get("confidence") in ("High", "Medium")]
        if len(per) >= MIN_FOR_STRENGTH:
            share = sum(1 for m in per if m["status"] == "in_range") / len(per)
            if share >= STRENGTH_SHARE:
                strengths.append({"metric": key, "name": names.get(key, key), "share_on_target": rnd(share, 2),
                                  "balls_measured": len(per), "median": rnd(meds[key]["median"], 2), "unit": units[key],
                                  "text": f"{names.get(key, key)} on target in {round(share * len(per))} of {len(per)} balls."})
    strengths.sort(key=lambda s: (-s["share_on_target"], -s["balls_measured"]))
    if ks and ks.get("median_score") is not None and ks["median_score"] >= 80:
        strengths.append({"metric": "kinematic_sequence", "name": "Kinematic sequence", "median": ks["median_score"],
                          "text": f"Proximal-to-distal sequencing (median score {ks['median_score']:.0f}/100)."})

    # ball by ball (for the strip and the metric-by-ball charts), and each fix's best and worst ball as evidence
    per_ball = []
    for d, r in zip(done, results, strict=True):
        a = d.get("analytics") or {}
        ks_ = a.get("kinematic_sequence") or {}
        per_ball.append({
            "delivery": d["id"], "number": d["number"], "analysis_id": r.get("id"),
            "ball_speed_kmh": r.get("ball_speed", {}).get("value_kmh"),
            "outside": sum(1 for m in r.get("metrics", []) if m.get("status") == "outside"),
            "sequence_score": ks_.get("score"), "action_type": (a.get("action_type") or {}).get("type"),
            "metrics": {m["key"]: {"value": m["value"], "status": m.get("status"), "frame": m.get("frame"),
                                   "view": m.get("view"), "confidence": m.get("confidence")}
                        for m in r.get("metrics", []) if m.get("value") is not None}})
    for f in fixes:
        f.update(evidence(f, per_ball))

    return {"deliveries": n, "ready": True, "per_ball": per_ball,
            "metrics": {k: {**{x: rnd(v[x], 2) for x in ("median", "iqr", "q1", "q3")}, "n": v["n"], "unit": units[k],
                            "name": names.get(k, k)} for k, v in meds.items()},
            "ball_speed": median_iqr(speeds) and {k: rnd(v, 1) if k != "n" else v for k, v in median_iqr(speeds).items()},
            "best_ball": best, "consistency": cons, "fatigue": fat, "kinematic_sequence": ks, "action_type": act,
            "phases": ph, "com": com, "fixes": fixes[:3], "strengths": strengths[:5]}


def _deviation(m: dict, fix: dict) -> float:
    """How far a ball's value is from the fix's target (0 = on target)."""
    v = m["value"]
    lo, hi = fix.get("target_min"), fix.get("target_max")
    if lo is not None and v < lo:
        return float(lo - v)
    if hi is not None and v > hi:
        return float(v - hi)
    return 0.0


def evidence(fix: dict, per_ball: list[dict]) -> dict:
    """The fix's best and worst ball (closest to / furthest from its target) with the frame it was measured on."""
    rows = [(b, b["metrics"][fix["metric"]]) for b in per_ball if fix["metric"] in b["metrics"]]
    if len(rows) < 2:
        return {"best_ball": None, "worst_ball": None}

    def pick(b: dict, m: dict) -> dict:
        return {"delivery": b["delivery"], "number": b["number"], "analysis_id": b["analysis_id"],
                "value": m["value"], "frame": m.get("frame"), "view": m.get("view")}
    srt = sorted(rows, key=lambda bm: (_deviation(bm[1], fix), bm[0]["number"]))
    return {"best_ball": pick(*srt[0]), "worst_ball": pick(*srt[-1])}


def compare(before: dict, after: dict, names: dict[str, str] | None = None) -> dict:
    """Change of each metric's session median (and ball speed) from one session summary to the next. "better" uses the
    metric's rule: max → lower is better, higher_better → higher, band → closer to the band; monitor metrics: None."""
    rules = benchmarks()
    names = names or {}
    out = []
    for k, a in (after.get("metrics") or {}).items():
        b = (before.get("metrics") or {}).get(k)
        if not b or b.get("unit") != a.get("unit"):
            continue
        r = rules.get(k, {})
        ch = a["median"] - b["median"]
        better = None
        if r.get("type") == "max":
            better = ch < 0
        elif r.get("type") == "higher_better":
            better = ch > 0
        elif r.get("type") == "band":
            lo, hi = r["band"]
            da, db = max(lo - a["median"], 0, a["median"] - hi), max(lo - b["median"], 0, b["median"] - hi)
            better = da < db if da != db else None
        if abs(ch) < 1e-9:
            better = None
        out.append({"metric": k, "name": a.get("name") or names.get(k, k), "unit": a["unit"], "before": b["median"],
                    "after": a["median"], "change": rnd(ch, 2), "better": better})
    out.sort(key=lambda c: (c["better"] is None, -abs(c["change"] or 0)))
    sp_b, sp_a = (before.get("ball_speed") or {}).get("median"), (after.get("ball_speed") or {}).get("median")
    cb, ca = ((before.get("consistency") or {}).get("score") or {}).get("score"), \
        ((after.get("consistency") or {}).get("score") or {}).get("score")
    return {"changes": out,
            "ball_speed": {"before": sp_b, "after": sp_a, "change": rnd(sp_a - sp_b, 1)} if sp_a is not None and sp_b is not None else None,
            "consistency": {"before": cb, "after": ca, "change": rnd(ca - cb, 0)} if ca is not None and cb is not None else None}
