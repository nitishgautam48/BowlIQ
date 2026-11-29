"""Automatic delivery segmentation (app/sessions/segment.py).

Fast: synthetic bowlers turned into per-frame detections. Slow (local clips only): five real side-on deliveries
joined into one "session" video, each release found within half a second."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.pipeline.tracking import Det
from app.pipeline.types import J
from app.sessions import segment
from tests.synthetic import synth_pose

CLIPS = Path(__file__).resolve().parent / "clips"
FFMPEG, FFPROBE = shutil.which("ffmpeg") or "ffmpeg", shutil.which("ffprobe") or "ffprobe"
FPS = 15.0


def _bowler(offset_frames: int, total: int) -> tuple[list[list[Det]], float]:
    """A synthetic delivery (generated at 30 fps, kept at 15) placed at offset_frames; returns dets and release time."""
    pose, truth = synth_pose(fps=30, n=66, bfc=31, ffc=41, release=47)
    kp = pose.kp[::2]
    dets: list[list[Det]] = [[] for _ in range(total)]
    for i, k in enumerate(kp):
        if 0 <= offset_frames + i < total:
            dets[offset_frames + i].append(Det(kp=k.copy()))
    return dets, (offset_frames + truth.release / 2) / FPS


def _merge(*parts: list[list[Det]]) -> list[list[Det]]:
    return [[d for p in parts for d in p[f]] for f in range(len(parts[0]))]


def _jogger(total: int, start: int) -> list[list[Det]]:
    """A fielder jogging across with the arms down: travels, but never gathers."""
    pose, _ = synth_pose(fps=30, n=66, bfc=31, ffc=41, release=47)
    dets: list[list[Det]] = [[] for _ in range(total)]
    for i, k in enumerate(pose.kp[:30:2]):
        k = k.copy()
        for w in ("left_wrist", "right_wrist"):
            k[J[w], 1] = k[J["left_hip"], 1]  # hands at hip height
        k[:, 1] += 400  # lower in the picture, a separate person
        if start + i < total:
            dets[start + i].append(Det(kp=k))
    return dets


def test_two_deliveries_found_and_the_jogger_ignored():
    total = 200
    a, ra = _bowler(10, total)
    b, rb = _bowler(120, total)
    found = segment.find_deliveries(_merge(a, b, _jogger(total, 70)), FPS, total / FPS)
    assert len(found) == 2
    for f, r in zip(found, (ra, rb), strict=True):
        assert abs(f.release_s - r) < 0.5
        assert f.clip_start_s <= r - 1.5 - 0.3 and f.clip_end_s >= r + 1.0  # 1.5 s before BFC … 1 s after release


def test_nothing_found_in_an_empty_video():
    assert segment.find_deliveries([[] for _ in range(100)], FPS, 100 / FPS) == []


def test_broken_track_pieces_are_stitched():
    total = 120
    a, r = _bowler(10, total)
    for f in (20, 21, 25):  # missed detections mid run-up
        a[f] = []
    found = segment.find_deliveries(a, FPS, total / FPS)
    assert len(found) == 1 and abs(found[0].release_s - r) < 0.5


@pytest.mark.slow
def test_real_session_video_all_deliveries_found(tmp_path):
    names = ["side_nets_60fps", "side_c1_30fps", "side_c2_30fps", "side_c4_30fps", "side_nets_30fps"]
    if not all((CLIPS / f"{n}.mp4").exists() for n in names):
        pytest.skip("regression clips not present (they're kept out of git)")
    lst, truth, t = tmp_path / "list.txt", [], 0.0
    for n in names:
        out = tmp_path / f"{n}.mp4"
        subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-i", str(CLIPS / f"{n}.mp4"), "-vf",
                        "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30",
                        "-an", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", str(out)], check=True)
        dur = float(subprocess.check_output([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of",
                                             "csv=p=0", str(out)]).decode())
        num, den = subprocess.check_output([FFPROBE, "-v", "error", "-select_streams", "v", "-show_entries",
                                            "stream=r_frame_rate", "-of", "csv=p=0", str(CLIPS / f"{n}.mp4")]).decode().strip().split("/")
        lab = json.loads((CLIPS / f"{n}.json").read_text())
        truth.append(t + lab["release_frame"] / (float(num) / float(den)))
        t += dur
        with lst.open("a") as f:
            f.write(f"file '{out}'\n")
    video = tmp_path / "session.mp4"
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(video)], check=True)
    found = segment.segment_video(video, tmp_path, t)
    assert len(found) == len(truth)
    assert np.max(np.abs(np.array([f.release_s for f in found]) - np.array(truth))) < 0.5
