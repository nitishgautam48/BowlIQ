"""3D body vs 2D on the side-on regression clips: knee and trunk angles at the key moments.

    python scripts/validate_body3d.py                 # every side-on clip in tests/clips
    python scripts/validate_body3d.py --clips side_nets_60fps side_c1_30fps

For each clip: the 2D side-on value (the validated measurement), the 3D body's value at the same frame, and the
difference; |difference| ≤ 7° passes. Re-run after installing GVHMR to validate the SMPL-X body.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CLIPS = Path(__file__).resolve().parents[2] / "tests" / "clips"
ROWS = [("front knee at FFC", "front_knee_angle_ffc", "front_knee", "ffc"),
        ("back knee at BFC", "back_knee_angle_bfc", "back_knee", "bfc"),
        ("front knee at release", "front_knee_angle_release", "front_knee", "release"),
        ("trunk flexion at release", "trunk_forward_flexion_release", "trunk_flexion", "release")]
LIMIT = 7.0


def side_on_clips() -> list[str]:
    out = []
    for j in sorted(CLIPS.glob("*.json")):
        if j.name == "best.json":
            continue
        view = json.loads(j.read_text()).get("view")
        views = view if isinstance(view, list) else [view]
        if views and views[0] == "side-on" and not j.stem.startswith(("synthetic", "broadcast")):
            out.append(j.stem)
    return out


def main(argv: list[str] | None = None) -> int:
    from app.cli.validate import _analyse
    from app.core.storage import AnalysisFiles
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="*")
    ap.add_argument("--engine", default="mediapipe")
    a = ap.parse_args(argv)
    clips = a.clips or side_on_clips()
    table, source = [], None
    for c in clips:
        video = CLIPS / f"{c}.mp4"
        if not video.exists():
            print(f"skip {c}: video not present")
            continue
        res = _analyse(video, a.engine, lifting=True)
        key = "va" + hashlib.sha1(f"{video.name}{video.stat().st_size}{a.engine}".encode()).hexdigest()[:16]  # noqa: S324  # nosec B324
        p = AnalysisFiles(key).dir / "body3d.json"
        if not p.exists():
            print(f"skip {c}: no 3D body ({(res.get('context') or {}).get('body3d')})")
            continue
        b = json.loads(p.read_text())
        source = b["label"]
        two_d = {m["key"]: m for m in res["metrics"]}
        src = (res.get("context") or {}).get("angle_sources") or {}
        for label, key2d, key3d, ev in ROWS:
            v2 = (src.get(key2d) or {}).get("2d")
            if v2 is None and two_d.get(key2d, {}).get("view") in ("side-on", None):
                v2 = two_d.get(key2d, {}).get("value")
            v3 = b["angles"][key3d][b["events"][ev]["frame"]]
            table.append({"clip": c, "metric": label, "2d": v2, "3d": v3,
                          "diff": None if v2 is None or v3 is None else round(v3 - v2, 1)})
    print(f"\n3D body source: {source}\n")
    print(f"{'clip':22s} {'metric':26s} {'2D':>7s} {'3D':>7s} {'3D−2D':>7s}  within {LIMIT:g}°")
    for r in table:
        f = lambda x: "  –" if x is None else f"{x:7.1f}"  # noqa: E731
        ok = "" if r["diff"] is None else ("yes" if abs(r["diff"]) <= LIMIT else "NO")
        print(f"{r['clip']:22s} {r['metric']:26s} {f(r['2d'])} {f(r['3d'])} {f(r['diff'])}  {ok}")
    print()
    for label, *_ in ROWS:
        d = [r["diff"] for r in table if r["metric"] == label and r["diff"] is not None]
        if d:
            print(f"{label:26s} mean |diff| {np.mean(np.abs(d)):5.1f}°  within {LIMIT:g}°: {sum(abs(x) <= LIMIT for x in d)}/{len(d)}")
        else:
            print(f"{label:26s} no 2D value on these clips")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
