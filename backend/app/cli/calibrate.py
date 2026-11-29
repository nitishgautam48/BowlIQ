"""Two-camera checkerboard calibration for Measured 3D.

Film, with each phone set up exactly as for the delivery (same position, zoom and resolution):
  1. an INTRINSICS clip per camera: wave a printed checkerboard around the frame (tilted, near and far), ~20 s;
  2. one EXTRINSICS frame per camera: the board lying flat on the pitch, visible to both cameras (a photo or a
     paused frame from each phone, same moment not needed — the board doesn't move).

  python scripts/calibrate_checkerboard.py --side-intrinsics side_board.mp4 --front-intrinsics front_board.mp4 \\
      --side-extrinsics side_flat.jpg --front-extrinsics front_flat.jpg --pattern 9x6 --square 0.024 \\
      --size 1280x720 --out calibration.json
then upload it:  PUT /api/v1/analysis/{id}/calibration  {"method": "provided", "side": …, "front": …}
(the file's "cameras" object) and recompute the delivery.

--size: the processed clip size BowlIQ uses (the long side is scaled to 1280 px); intrinsics are rescaled to it.
World frame: the board's corner at the origin, the board flat on y = 0 (so the ground is level), its rows along x.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _frames(path: Path, every: int = 5, limit: int = 60) -> list[np.ndarray]:
    import cv2
    if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
        return [cv2.imread(str(path))]
    cap = cv2.VideoCapture(str(path))
    out, i = [], 0
    while len(out) < limit:
        ok, fr = cap.read()
        if not ok:
            break
        if i % every == 0:
            out.append(fr)
        i += 1
    cap.release()
    return out


def _rescale(K: np.ndarray, src: tuple[int, int], dst: tuple[int, int]) -> np.ndarray:
    sx, sy = dst[0] / src[0], dst[1] / src[1]
    K = K.copy()
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    return K


def main(argv: list[str] | None = None) -> int:
    import cv2

    from app.pipeline.body3d.twocam import board_pose, calibrate_checkerboard
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for v in ("side", "front"):
        ap.add_argument(f"--{v}-intrinsics", type=Path, required=True)
        ap.add_argument(f"--{v}-extrinsics", type=Path, required=True)
    ap.add_argument("--pattern", default="9x6", help="inner corners, columns x rows")
    ap.add_argument("--square", type=float, required=True, help="square size in metres")
    ap.add_argument("--size", default="1280x720", help="the processed clip size (width x height)")
    ap.add_argument("--out", type=Path, default=Path("calibration.json"))
    a = ap.parse_args(argv)
    pattern = tuple(int(x) for x in a.pattern.lower().split("x"))
    size = tuple(int(x) for x in a.size.lower().split("x"))
    cams = {}
    for v in ("side", "front"):
        frames = _frames(getattr(a, f"{v}_intrinsics"))
        K, dist, rms = calibrate_checkerboard(frames, pattern, a.square)
        src = (frames[0].shape[1], frames[0].shape[0])
        ext = _frames(getattr(a, f"{v}_extrinsics"), every=1, limit=1)[0]
        ext = cv2.resize(ext, size) if (ext.shape[1], ext.shape[0]) != size else ext
        Ks = _rescale(K, src, size)
        cams[v] = board_pose(ext, Ks, dist, pattern, a.square, size)
        cams[v]["intrinsics_rms_px"] = round(rms, 3)
        print(f"{v}: intrinsics RMS {rms:.2f} px, board reprojection {cams[v]['reprojection_px']:.2f} px")
    a.out.write_text(json.dumps({"method": "checkerboard", "cameras": cams}, indent=2))
    print(f"Wrote {a.out}. Upload its cameras with PUT /api/v1/analysis/<id>/calibration (method: provided).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
