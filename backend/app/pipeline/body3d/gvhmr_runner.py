"""Run GVHMR on one delivery window. Executed by BowlIQ with GVHMR's own Python (its conda env), cwd = the GVHMR
repo. It reuses GVHMR's demo pipeline but feeds it BowlIQ's bowler bounding boxes and 2D keypoints (so GVHMR can't
lock onto another person) and skips the demo's rendering step.

    python gvhmr_runner.py --video clip.mp4 --inputs inputs.npz --output_root OUT [--static_cam] [--f_mm 24]
inputs.npz: bbx_xyxy (L, 4) pixels, kp2d (L, 17, 3) COCO-17 x, y, confidence.
Writes OUT/<video stem>/hmr4d_results.pt (GVHMR's format: smpl_params_global / smpl_params_incam, K_fullimg).
"""
import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--static_cam", action="store_true")
    ap.add_argument("--f_mm", type=int, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    import numpy as np
    import torch
    sys.argv = ["demo.py", "--video", a.video, "--output_root", a.output_root] + (["-s"] if a.static_cam else []) + \
               (["--f_mm", str(a.f_mm)] if a.f_mm else [])
    from tools.demo.demo import load_data_dict, parse_args_to_cfg, run_preprocess
    import hydra
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
    from hmr4d.utils.net_utils import detach_to_cpu

    cfg = parse_args_to_cfg()
    paths = cfg.paths
    z = np.load(a.inputs)
    xyxy = torch.from_numpy(z["bbx_xyxy"]).float()
    torch.save({"bbx_xyxy": xyxy, "bbx_xys": get_bbx_xys_from_xyxy(xyxy, base_enlarge=1.2).float()}, paths.bbx)
    torch.save(torch.from_numpy(z["kp2d"]).float(), paths.vitpose)
    run_preprocess(cfg)  # bbx and 2D keypoints are ours; only the image features (and camera motion) are computed
    data = load_data_dict(cfg)
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    model = model.eval().cuda()
    with torch.no_grad():
        pred = detach_to_cpu(model.predict(data, static_cam=cfg.static_cam))
    torch.save(pred, paths.hmr4d_results)
    print(f"BOWLIQ_RESULTS={paths.hmr4d_results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
