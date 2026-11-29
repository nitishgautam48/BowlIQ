"""Pace model: which technique metrics go with ball speed for THIS bowler, across sessions.

Activates at MIN_DELIVERIES deliveries with a measured ball speed from at least MIN_SESSIONS sessions.

  1. Ridge regression (standardised metrics → km/h), alpha chosen by leave-one-session-out cross-validation (LOSO):
     each session is predicted by a model fitted on the others, so a relationship has to carry over from one day
     to another, not just fit one session's noise.
  2. XGBoost + SHAP (optional: pip install -r requirements-analytics.txt): the same LOSO folds with a small
     gradient-boosted model; SHAP values give each metric's contribution and its direction per fold.

Only relationships that hold across sessions are reported: the effect has the same sign in at least SIGN_AGREE of
the folds, is at least MIN_EFFECT km/h per standard deviation, and the model predicts held-out sessions better than
their mean (LOSO R² > 0). Everything is per bowler and observational: "faster balls came with a straighter front
knee", not proof that straightening it adds pace.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.analytics.util import rnd

MIN_DELIVERIES = 100
MIN_SESSIONS = 3
MIN_COVERAGE = 0.7
ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
SIGN_AGREE = 0.9
MIN_EFFECT = 0.25  # km/h per SD


def _matrix(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    keys = sorted({k for r in rows for k in r["metrics"]})
    keep = [k for k in keys if np.mean([r["metrics"].get(k) is not None for r in rows]) >= MIN_COVERAGE]
    X = np.array([[np.nan if r["metrics"].get(k) is None else r["metrics"][k] for k in keep] for r in rows], float)
    y = np.array([r["speed"] for r in rows], float)
    g = np.array([str(r["session_id"]) for r in rows])
    return X, y, g, keep


def _prep(Xtr: np.ndarray, Xte: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd < 1e-9] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    ym = y.mean()
    A = X.T @ X + alpha * np.eye(X.shape[1])
    beta = np.linalg.solve(A, X.T @ (y - ym))
    return float(ym), beta


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - p) ** 2).sum()) / ss if ss > 0 else 0.0


def loso_ridge(X: np.ndarray, y: np.ndarray, g: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """(held-out predictions, per-fold standardised coefficients (folds × features))."""
    pred = np.empty_like(y)
    coefs = []
    for s in np.unique(g):
        te = g == s
        Xtr, Xte = _prep(X[~te], X[te])
        b0, beta = ridge_fit(Xtr, y[~te], alpha)
        pred[te] = b0 + Xte @ beta
        coefs.append(beta)
    return pred, np.array(coefs)


def _stable(coefs: np.ndarray, keys: list[str]) -> list[dict]:
    out = []
    for j, k in enumerate(keys):
        c = coefs[:, j]
        sign = np.sign(np.median(c))
        agree = float(np.mean(np.sign(c) == sign)) if sign != 0 else 0.0
        eff = float(np.median(c))
        if agree >= SIGN_AGREE and abs(eff) >= MIN_EFFECT:
            out.append({"metric": k, "kmh_per_sd": rnd(eff, 2), "sign_agreement": rnd(agree, 2),
                        "direction": "higher → faster" if eff > 0 else "lower → faster"})
    return sorted(out, key=lambda d: -abs(d["kmh_per_sd"]))


def _xgb_shap(X: np.ndarray, y: np.ndarray, g: np.ndarray, keys: list[str]) -> Optional[dict]:
    try:
        import shap
        import xgboost as xgb
    except ImportError:
        return None
    pred = np.empty_like(y)
    dirs, mags = [], []
    for s in np.unique(g):
        te = g == s
        Xtr, Xte = _prep(X[~te], X[te])
        m = xgb.XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0)
        m.fit(Xtr, y[~te])
        pred[te] = m.predict(Xte)
        sv = shap.TreeExplainer(m).shap_values(Xtr)
        mags.append(np.abs(sv).mean(axis=0))
        d = []
        for j in range(len(keys)):
            x = Xtr[:, j]
            d.append(np.sign(np.corrcoef(x, sv[:, j])[0, 1]) if np.std(x) > 0 and np.std(sv[:, j]) > 0 else 0.0)
        dirs.append(d)
    dirs, mags = np.array(dirs), np.array(mags)
    r2 = _r2(y, pred)
    rel = []
    for j, k in enumerate(keys):
        sign = np.sign(np.median(dirs[:, j]))
        agree = float(np.mean(dirs[:, j] == sign)) if sign != 0 else 0.0
        if agree >= SIGN_AGREE:
            rel.append({"metric": k, "mean_abs_shap_kmh": rnd(np.mean(mags[:, j]), 2), "sign_agreement": rnd(agree, 2),
                        "direction": "higher → faster" if sign > 0 else "lower → faster"})
    rel.sort(key=lambda d: -d["mean_abs_shap_kmh"])
    return {"loso_r2": rnd(r2, 3), "loso_mae_kmh": rnd(np.mean(np.abs(y - pred)), 2),
            "relationships": rel if r2 > 0 else []}


def analyse(rows: list[dict], names: dict[str, str] | None = None) -> dict:
    """rows: [{session_id, speed (km/h), metrics: {key: value}}] for deliveries WITH a ball speed."""
    names = names or {}
    rows = [r for r in rows if r.get("speed") is not None]
    n, ns = len(rows), len({str(r["session_id"]) for r in rows})
    base = {"deliveries_with_speed": n, "sessions": ns, "needed": MIN_DELIVERIES, "needed_sessions": MIN_SESSIONS}
    if n < MIN_DELIVERIES or ns < MIN_SESSIONS:
        return {**base, "active": False,
                "reason": f"Needs {MIN_DELIVERIES} deliveries with a ball speed from {MIN_SESSIONS}+ sessions "
                          f"(have {n} from {ns})."}
    X, y, g, keys = _matrix(rows)
    if not keys:
        return {**base, "active": False, "reason": "No metric was measured in enough of the deliveries."}
    best = max(ALPHAS, key=lambda a: _r2(y, loso_ridge(X, y, g, a)[0]))
    pred, coefs = loso_ridge(X, y, g, best)
    r2 = _r2(y, pred)
    stable = _stable(coefs, keys) if r2 > 0 else []
    for d in stable:
        d["name"] = names.get(d["metric"], d["metric"])
    xs = _xgb_shap(X, y, g, keys)
    if xs:
        for d in xs["relationships"]:
            d["name"] = names.get(d["metric"], d["metric"])
        confirmed = {d["metric"] for d in xs["relationships"]}
        for d in stable:
            d["confirmed_by_shap"] = d["metric"] in confirmed
    return {**base, "active": True, "features": keys,
            "ridge": {"alpha": best, "loso_r2": rnd(r2, 3), "loso_mae_kmh": rnd(np.mean(np.abs(y - pred)), 2),
                      "relationships": stable},
            "xgboost_shap": xs if xs else {"available": False,
                                            "reason": "Install requirements-analytics.txt for the XGBoost + SHAP stage."},
            "note": "Relationships are this bowler's, across sessions, and observational (not proof of cause)."}
