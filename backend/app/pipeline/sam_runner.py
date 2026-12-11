"""Run SAM 3.1 on one prepared clip and save every person's mask per frame. Executed by BowlIQ with SAM 3.1's own
Python (a separate Python 3.12 env with the `sam3` package, PyTorch + CUDA): it never imports BowlIQ code.

    python sam_runner.py --video prep.mp4 --out masks.npz --frame 120 [--prompt person] [--checkpoint ckpt.pt]
                         [--mask_max_side 160] [--use_fa3]

Uses the official predictor API (facebookresearch/sam3): build_sam3_predictor(version="sam3.1") →
handle_request start_session / add_prompt(text) → handle_stream_request propagate_in_video (both directions) →
close_session. The text prompt makes SAM track every person (SAM 3.1 tracks up to 16 objects in one pass); BowlIQ
then picks the bowler among them. A box prompt is not used on purpose: in SAM 3 a box is an exemplar ("find more like
this"), not "follow this one".

masks.npz: obj_ids (K,), masks = np.packbits(bool (F, K, h, w), axis=-1), shape (F, K, h, w), size (W, H) of the clip.
"""
import os
import sys

# This file lives next to BowlIQ's own modules (one is called types.py): run as a script, its folder would come first
# on sys.path and shadow Python's standard library. Drop it before importing anything else.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE]

import argparse  # noqa: E402


def _np(x):
    import numpy as np
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy() if x.dtype.is_floating_point else x.detach().cpu().numpy()
    return np.asarray(x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--prompt", default="person")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--mask_max_side", type=int, default=160)
    ap.add_argument("--use_fa3", action="store_true")
    a = ap.parse_args()

    import cv2
    import numpy as np
    import torch
    from sam3.model_builder import build_sam3_predictor

    if not torch.cuda.is_available():
        print("BOWLIQ_SAM_ERROR=SAM 3.1 needs an NVIDIA GPU with CUDA (torch.cuda.is_available() is False).")
        return 3
    cap = cv2.VideoCapture(a.video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if W <= 0 or H <= 0:
        print("BOWLIQ_SAM_ERROR=The clip could not be read.")
        return 4
    k = a.mask_max_side / max(W, H)
    mw, mh = max(8, int(round(W * k))), max(8, int(round(H * k)))

    predictor = build_sam3_predictor(version="sam3.1", checkpoint_path=a.checkpoint or None, use_fa3=a.use_fa3,
                                     compile=False)
    sid = predictor.handle_request({"type": "start_session", "resource_path": a.video})["session_id"]
    per_frame: dict[int, dict[int, np.ndarray]] = {}

    def keep(frame_idx: int, out: dict) -> None:
        ids = _np(out.get("out_obj_ids", [])).astype(int).reshape(-1)
        masks = _np(out.get("out_binary_masks", np.zeros((0, H, W), bool)))
        row = per_frame.setdefault(int(frame_idx), {})
        for i, oid in enumerate(ids.tolist()):
            m = masks[i].astype(np.uint8)
            if m.ndim == 3:  # (1, H, W)
                m = m[0]
            if not m.any():
                continue
            row[oid] = cv2.resize(m, (mw, mh), interpolation=cv2.INTER_AREA) > 0

    try:
        r = predictor.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": int(a.frame),
                                      "text": a.prompt})
        keep(r.get("frame_index", a.frame), r.get("outputs", {}))
        for resp in predictor.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                                     "propagation_direction": "both",
                                                     "start_frame_index": int(a.frame)}):
            keep(resp["frame_index"], resp["outputs"])
    finally:
        try:
            predictor.handle_request({"type": "close_session", "session_id": sid})
        finally:
            if hasattr(predictor, "shutdown"):
                predictor.shutdown()

    obj_ids = sorted({oid for row in per_frame.values() for oid in row})
    F = max(n_frames, (max(per_frame) + 1) if per_frame else 0)
    masks = np.zeros((F, len(obj_ids), mh, mw), bool)
    col = {oid: j for j, oid in enumerate(obj_ids)}
    for f, row in per_frame.items():
        if 0 <= f < F:
            for oid, m in row.items():
                masks[f, col[oid]] = m
    np.savez_compressed(a.out, obj_ids=np.array(obj_ids, np.int64), masks=np.packbits(masks, axis=-1),
                        shape=np.array(masks.shape, np.int64), size=np.array([W, H], np.int64))
    print(f"BOWLIQ_SAM=ok frames={F} objects={len(obj_ids)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
