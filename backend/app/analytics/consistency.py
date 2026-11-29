"""Consistency across a session's deliveries.

  per metric          mean, SD and coefficient of variation (CV = SD / |mean|, %) across the deliveries
  release point       scatter of (release ahead of the front foot, release height), both % of height, with its spread
                      and 95 % ellipse
  repeatability       mean dynamic-time-warping (DTW) distance between every pair of deliveries' normalised joint
                      trajectories (BFC − 0.2 s … release + 0.2 s, resampled to 50 Hz real time, pelvis-relative,
                      in body heights; 3D when lifted, else 2D); 0 = identical actions. Score = 100·exp(−d / REP_SCALE)
  anomalies           a delivery more than 2 SD from the mean of the session's other deliveries on at least
                      ANOMALY_METRICS metrics (leave-one-out, so an outlier can't mask itself)
  consistency score   0–100: half from the typical CV of the angle/stride metrics, half from repeatability
"""
from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np

from app.analytics.trace import DeliveryTrace
from app.analytics.util import rnd
from app.pipeline.types import J

Z_ANOMALY = 2.0
ANOMALY_METRICS = 3
MIN_FOR_ANOMALY = 5
REP_SCALE = 0.15  # body heights: a mean DTW distance this large scores 37
CV_SCALE = 10.0  # %: a typical CV this large scores 37
RATE = 50.0
MAX_DTW = 60  # deliveries compared pairwise (1770 pairs) — enough for a session, bounded time
CV_SKIP_UNITS = {"ms"}  # timing metrics: SD is reported, CV isn't meaningful around a moving zero


def metric_stats(rows: list[dict[str, Optional[float]]]) -> dict[str, dict]:
    """rows: one {metric: value} per delivery → {metric: {mean, sd, cv_pct, n, min, max}}."""
    keys = sorted({k for r in rows for k in r})
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])], float)
        if len(v) < 2:
            continue
        mean, sd = float(v.mean()), float(v.std(ddof=1))
        cv = 100.0 * sd / abs(mean) if abs(mean) > 1e-6 else None
        out[k] = {"mean": rnd(mean, 2), "sd": rnd(sd, 2), "cv_pct": rnd(cv, 1), "n": int(len(v)),
                  "min": rnd(v.min(), 2), "max": rnd(v.max(), 2)}
    return out


def release_scatter(points: list[tuple[Optional[float], Optional[float]]]) -> Optional[dict]:
    """points: (x = release ahead of front foot, y = release height), % of height."""
    p = np.array([q for q in points if q[0] is not None and q[1] is not None], float)
    if len(p) < 2:
        return None
    mean = p.mean(axis=0)
    cov = np.cov(p.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 0, None)
    k = 2.4477  # sqrt(chi2(2 dof, 0.95))
    return {"points": [[rnd(a, 1), rnd(b, 1)] for a, b in p], "mean": [rnd(mean[0], 1), rnd(mean[1], 1)],
            "sd": [rnd(np.sqrt(cov[0, 0]), 2), rnd(np.sqrt(cov[1, 1]), 2)],
            "ellipse_95": {"axes": [rnd(k * np.sqrt(vals[1]), 2), rnd(k * np.sqrt(vals[0]), 2)],
                           "angle_deg": rnd(np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1])), 1)},
            "unit": "% height"}


def trajectory(tr: DeliveryTrace, use_3d: bool = True) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """((T, D) normalised trajectory for DTW, (D_all,) mask of the coordinates kept), or None."""
    ev = tr.events
    a, b = ev["bfc"] - int(0.2 * tr.fps), ev["release"] + int(0.2 * tr.fps)
    a, b = max(0, a), min(tr.n - 1, b)
    if b - a < 3:
        return None
    if use_3d and tr.has_3d:
        x = tr.xyz[a:b + 1].copy()
        x = x - x[:, :1]
        scale = tr.body_height_px
    else:
        x = tr.xy[a:b + 1].copy()
        mh = 0.5 * (x[:, J["left_hip"]] + x[:, J["right_hip"]])
        x = x - mh[:, None]
        scale = tr.body_height_px
    x = x / scale
    t = np.arange(len(x)) / tr.fps
    t2 = np.arange(0, t[-1] + 1e-9, 1.0 / RATE)
    flat = x.reshape(len(x), -1)
    ok = np.isfinite(flat).all(axis=0)
    if ok.sum() < 6:
        return None
    flat = flat[:, ok]
    return np.stack([np.interp(t2, t, flat[:, j]) for j in range(flat.shape[1])], axis=1), ok


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Mean per-step distance along the optimal DTW path (per-frame Euclidean distance / sqrt(joints))."""
    n, m = len(a), len(b)
    dims = 3 if a.shape[1] % 3 == 0 else 2
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1) / max(a.shape[1] / dims, 1))  # RMS per joint
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1))
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = (acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
            k = int(np.argmin(choices))
            prev = ((i - 1, j), (i, j - 1), (i - 1, j - 1))[k]
            acc[i, j] = d[i - 1, j - 1] + choices[k]
            steps[i, j] = steps[prev] + 1
    return float(acc[n, m] / max(steps[n, m], 1))


def repeatability(traces: list[DeliveryTrace]) -> Optional[dict]:
    use_3d = all(tr.has_3d for tr in traces)  # one space for every delivery, so the distances compare
    trajs = []
    for tr in traces[:MAX_DTW]:
        r = trajectory(tr, use_3d)
        if r is not None:
            trajs.append(r)
    if len(trajs) < 2:
        return None
    dists = []
    for (a, oka), (b, okb) in combinations(trajs, 2):
        if len(oka) != len(okb):
            continue
        both = oka & okb
        ia = np.cumsum(oka)[both] - 1  # columns of a/b that are present in both
        ib = np.cumsum(okb)[both] - 1
        if len(ia) < 6:
            continue
        dists.append(dtw(a[:, ia], b[:, ib]))
    if not dists:
        return None
    d = float(np.mean(dists))
    return {"mean_dtw_bh": rnd(d, 4), "pairs": len(dists), "score": rnd(100.0 * np.exp(-d / REP_SCALE), 0),
            "space": "3D" if use_3d else "2D"}


def anomalies(rows: list[dict[str, Optional[float]]], ids: list[str]) -> list[dict]:
    if len(rows) < MIN_FOR_ANOMALY:
        return []
    keys = sorted({k for r in rows for k in r})
    out = []
    for i, r in enumerate(rows):
        off = []
        for k in keys:
            v = r.get(k)
            if v is None or not np.isfinite(v):
                continue
            # compared with the REST of the session (leave-one-out): an outlier can't inflate the spread it's judged by
            others = np.array([o[k] for j, o in enumerate(rows) if j != i and o.get(k) is not None and np.isfinite(o[k])])
            if len(others) < MIN_FOR_ANOMALY - 1:
                continue
            m, sd = float(others.mean()), float(others.std(ddof=1))
            if sd <= 0:
                continue
            z = (v - m) / sd
            if abs(z) > Z_ANOMALY:
                off.append({"metric": k, "z": rnd(z, 2), "value": rnd(v, 2), "mean": rnd(m, 2)})
        if len(off) >= ANOMALY_METRICS:
            out.append({"delivery": ids[i], "metrics": off})
    return out


def score(stats: dict[str, dict], units: dict[str, str], rep: Optional[dict]) -> Optional[dict]:
    cvs = [s["cv_pct"] for k, s in stats.items() if s.get("cv_pct") is not None and units.get(k) not in CV_SKIP_UNITS]
    cv_part = 100.0 * np.exp(-float(np.median(cvs)) / CV_SCALE) if cvs else None
    rep_part = rep["score"] if rep else None
    parts = [p for p in (cv_part, rep_part) if p is not None]
    if not parts:
        return None
    return {"score": rnd(np.mean(parts), 0), "metric_cv_median_pct": rnd(np.median(cvs), 1) if cvs else None,
            "metric_part": rnd(cv_part, 0), "repeatability_part": rnd(rep_part, 0)}
