"""Session report PDF (reportlab): header numbers, the session story, a ball-by-ball table, release-point and
speed-by-ball charts, the top fixes with their best and worst ball, and strengths. Every number comes from the cached
session summary."""
from __future__ import annotations

import io
from typing import Optional

from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.analysis.rules import fmt
from app.report.pdf import _esc, _styles

GREEN = colors.HexColor("#0C7A3E")
GREY = colors.HexColor("#6B7178")


def _num(v: Optional[float], d: int = 1) -> str:
    return "–" if v is None else f"{v:.{d}f}"


def _scatter(points: list[list[float]], w: float = 80 * mm, h: float = 55 * mm) -> Drawing:
    d = Drawing(w, h)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs) - 2, max(xs) + 2
    y0, y1 = min(ys) - 2, max(ys) + 2
    sx = lambda x: 28 + (x - x0) / max(x1 - x0, 1e-6) * (w - 36)  # noqa: E731
    sy = lambda y: 18 + (y - y0) / max(y1 - y0, 1e-6) * (h - 26)  # noqa: E731
    d.add(Line(28, 18, w - 8, 18, strokeColor=GREY, strokeWidth=0.5))
    d.add(Line(28, 18, 28, h - 8, strokeColor=GREY, strokeWidth=0.5))
    for x, y in points:
        d.add(Circle(sx(x), sy(y), 2.4, fillColor=GREEN, strokeColor=None))
    d.add(String(28, 4, "release ahead of front foot (% height) →", fontSize=6, fillColor=GREY))
    d.add(String(2, h - 6, "height (% height)", fontSize=6, fillColor=GREY))
    return d


def _speed_line(balls: list[int], speeds: list[float], w: float = 80 * mm, h: float = 55 * mm) -> Drawing:
    d = Drawing(w, h)
    b0, b1 = min(balls), max(balls)
    v0, v1 = min(speeds) - 2, max(speeds) + 2
    sx = lambda x: 28 + (x - b0) / max(b1 - b0, 1e-6) * (w - 36)  # noqa: E731
    sy = lambda y: 18 + (y - v0) / max(v1 - v0, 1e-6) * (h - 26)  # noqa: E731
    d.add(Line(28, 18, w - 8, 18, strokeColor=GREY, strokeWidth=0.5))
    d.add(Line(28, 18, 28, h - 8, strokeColor=GREY, strokeWidth=0.5))
    pts = []
    for b, v in zip(balls, speeds, strict=True):
        pts += [sx(b), sy(v)]
        d.add(Circle(sx(b), sy(v), 2, fillColor=GREEN, strokeColor=None))
    d.add(PolyLine(pts, strokeColor=GREEN, strokeWidth=1))
    d.add(String(28, 4, f"ball number →   speed {v0 + 2:.0f}–{v1 - 2:.0f} km/h", fontSize=6, fillColor=GREY))
    return d


def build_session_pdf(ts, counts: dict, sm: dict) -> bytes:
    S = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=14 * mm, title=f"BowlIQ session {ts.date}")
    st: list = [Paragraph("BowlIQ session report", S["h1"]),
                Paragraph(_esc(f"{ts.date} · {ts.type} · {counts['deliveries']} balls ({counts['analysed']} analysed)"),
                          S["small"]), Spacer(1, 6)]
    if not sm.get("ready"):
        st.append(Paragraph("No delivery of this session has been analysed yet.", S["body"]))
        doc.build(st)
        return buf.getvalue()
    sp = sm.get("ball_speed")
    cons = ((sm.get("consistency") or {}).get("score") or {}).get("score")
    act = (sm.get("action_type") or {}).get("type")
    head = [["Median speed", "Consistency", "Action type", "Best ball"],
            [f"{_num(sp['median'])} km/h (IQR {_num(sp['iqr'])})" if sp else "not measured",
             f"{cons:.0f} / 100" if cons is not None else "–", act or "–",
             f"Ball {sm['best_ball']['number']}" if sm.get("best_ball") else "–"]]
    t = Table(head, colWidths=[44 * mm] * 4)
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (-1, 0), GREY),
                           ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold")]))
    st += [t, Spacer(1, 8), Paragraph("Top fixes (session medians)", S["h2"])]
    for i, f in enumerate(sm.get("fixes") or [], 1):
        ev = ""
        if f.get("best_ball") and f.get("worst_ball"):
            ev = (f" Best: ball {f['best_ball']['number']} ({fmt(f['best_ball']['value'], f['unit'])}); worst: ball "
                  f"{f['worst_ball']['number']} ({fmt(f['worst_ball']['value'], f['unit'])}).")
        st.append(Paragraph(f"<b>{i}. {_esc(f['title'])}</b> — median {fmt(f['measured'], f['unit'])} (target "
                            f"{_esc(f.get('target_text') or '–')}); outside the target in {f['balls_outside']} of "
                            f"{f['balls_measured']} balls.{_esc(ev)}", S["body"]))
    if not sm.get("fixes"):
        st.append(Paragraph("No issue crossed a research threshold on the session medians.", S["body"]))
    flags = (sm.get("fatigue") or {}).get("flags") or []
    if flags:
        st.append(Paragraph("Fatigue / drift", S["h2"]))
        st += [Paragraph(_esc(fl["text"]), S["body"]) for fl in flags]
    if sm.get("strengths"):
        st.append(Paragraph("Strengths", S["h2"]))
        st += [Paragraph(_esc(x["text"]), S["body"]) for x in sm["strengths"]]
    charts = []
    rp = (sm.get("consistency") or {}).get("release_point")
    if rp and len(rp.get("points", [])) >= 2:
        charts.append(_scatter(rp["points"]))
    pb = [b for b in sm.get("per_ball") or [] if b.get("ball_speed_kmh") is not None]
    if len(pb) >= 2:
        charts.append(_speed_line([b["number"] for b in pb], [b["ball_speed_kmh"] for b in pb]))
    if charts:
        st += [Paragraph("Charts", S["h2"]), Table([charts])]
    st.append(Paragraph("Ball by ball", S["h2"]))
    keys = [k for k in ("stride_length_pct_height", "front_knee_flexion_ffc_to_release", "trunk_forward_flexion_release",
                        "release_height_pct_height") if k in (sm.get("metrics") or {})]
    rows = [["Ball", "Speed (km/h)", "Off target"] + [sm["metrics"][k]["name"][:22] for k in keys]]
    rows.extend([str(b["number"]), _num(b.get("ball_speed_kmh")), str(b["outside"])] +
                [_num((b["metrics"].get(k) or {}).get("value")) for k in keys] for b in sm.get("per_ball") or [])
    bt = Table(rows, repeatRows=1)
    bt.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("TEXTCOLOR", (0, 0), (-1, 0), GREY),
                            ("LINEBELOW", (0, 0), (-1, 0), 0.5, GREY)]))
    st += [bt, Spacer(1, 8), Paragraph("Measured from video by BowlIQ. Angles from one camera carry the confidence shown "
                                       "in the app; this report is coaching guidance, not a diagnosis.", S["small"])]
    doc.build(st)
    return buf.getvalue()
