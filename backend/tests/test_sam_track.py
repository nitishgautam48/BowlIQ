"""Optional SAM 3.1 bowler tracking: the runner's contract with the official sam3 predictor API (run against a stand-in
sam3 package that rejects requests the real predictor wouldn't accept), picking the bowler's mask, assigning pose
detections to it through an occlusion, and falling back to the regular tracker whenever SAM isn't usable."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.pipeline import sam_track as ST
from app.pipeline import tracking as TR
from app.pipeline.params import P
from app.pipeline.types import N_JOINTS, J

RUNNER = Path(ST.__file__).with_name("sam_runner.py")
W, H, F = 320, 180, 40


# ───────────────────────── synthetic net: the bowler and a look-alike crossing in front ─────────────────────────

def person(cx: float, cy: float, s: float = 60.0) -> np.ndarray:
    """A standing skeleton (N_JOINTS, 3) centred at (cx, cy), s px tall."""
    kp = np.full((N_JOINTS, 3), np.nan)
    pts = {"nose": (0, -0.45), "left_eye": (-0.03, -0.47), "right_eye": (0.03, -0.47), "left_ear": (-0.06, -0.45),
           "right_ear": (0.06, -0.45), "left_shoulder": (-0.12, -0.3), "right_shoulder": (0.12, -0.3),
           "left_elbow": (-0.16, -0.12), "right_elbow": (0.16, -0.12), "left_wrist": (-0.18, 0.02),
           "right_wrist": (0.18, 0.02), "left_hip": (-0.08, 0.02), "right_hip": (0.08, 0.02),
           "left_knee": (-0.09, 0.25), "right_knee": (0.09, 0.25), "left_ankle": (-0.1, 0.48), "right_ankle": (0.1, 0.48)}
    for n, (dx, dy) in pts.items():
        kp[J[n]] = (cx + dx * s, cy + dy * s, 0.9)
    return kp


def scene():
    """Bowler runs left→right; a look-alike walks right→left and crosses in front (frames ~17-23), same size,
    no appearance signature — the motion/appearance tracker has nothing to tell them apart by."""
    bowler = [(40 + 6 * f, 100.0) for f in range(F)]
    other = [(280 - 6 * f, 102.0) for f in range(F)]
    dets = [[TR.Det(person(*bowler[f])), TR.Det(person(*other[f]))] for f in range(F)]
    return bowler, other, dets


def masks_for(centres_by_obj: list[list[tuple[float, float]]], mh: int = 90, mw: int = 160) -> np.ndarray:
    """What SAM would return: one filled body outline per object per frame (downscaled), occluded parts removed."""
    k = mw / W
    out = np.zeros((F, len(centres_by_obj), mh, mw), bool)
    for f in range(F):
        for j, cs in enumerate(centres_by_obj):
            cx, cy = cs[f]
            m = np.zeros((mh, mw), np.uint8)
            cv2.ellipse(m, (int(cx * k), int(cy * k)), (int(10 * k * 1.1), int(32 * k)), 0, 0, 360, 1, -1)
            out[f, j] = m > 0
    # the object listed last is in front: where they overlap, the one behind loses those pixels (true occlusion)
    if len(centres_by_obj) > 1:
        for f in range(F):
            out[f, 0] &= ~out[f, 1]
    return out


def save_npz(path: Path, masks: np.ndarray, obj_ids=None):
    obj_ids = obj_ids if obj_ids is not None else list(range(1, masks.shape[1] + 1))
    np.savez_compressed(path, obj_ids=np.array(obj_ids), masks=np.packbits(masks, axis=-1),
                        shape=np.array(masks.shape), size=np.array([W, H]))


@pytest.fixture
def sam_on(monkeypatch):
    monkeypatch.setitem(P.tracking.sam, "mode", "auto")
    yield
    monkeypatch.setitem(P.tracking.sam, "mode", "off")


def fake_runner(masks):
    def run(cmd):
        out = Path(cmd[cmd.index("--out") + 1])
        save_npz(out, masks)
        return 0
    return run


# ───────────────────────── tests ─────────────────────────

def test_off_by_default_and_never_runs():
    assert str(P.tracking.sam.mode) == "off" and not ST.enabled()
    raw = TR.RawDetections([[]], 30.0, W, H, "cpu", video="x.mp4")
    assert ST.follow(raw, [[]], 0, (0, 0, 1, 1), N_JOINTS, runner=lambda c: pytest.fail("ran")) is None


def test_load_roundtrip(tmp_path):
    bowler, other, _ = scene()
    m = masks_for([bowler, other])
    save_npz(tmp_path / "m.npz", m)
    sm = ST.load(tmp_path / "m.npz")
    assert sm.masks.shape == m.shape and (sm.masks == m).all() and sm.scale == (0.5, 0.5)


def test_picks_the_bowler_mask_from_the_seed_box(tmp_path):
    bowler, other, dets = scene()
    sm = ST.SamMasks(np.array([7, 9]), masks_for([bowler, other]), W, H)
    k, cover = ST.bowler_object(sm, 5, TR.bbox(dets[5][0].kp))
    assert k == 0 and cover > 0.3
    k, _ = ST.bowler_object(sm, 5, TR.bbox(dets[5][1].kp))
    assert k == 1


def test_assignment_keeps_the_bowler_through_the_crossing(sam_on):
    bowler, other, dets = scene()
    masks = masks_for([bowler, other])
    raw = TR.RawDetections(dets, 30.0, W, H, "cpu", video="clip.mp4")
    res = ST.follow(raw, dets, 2, TR.bbox(dets[2][0].kp), N_JOINTS, runner=fake_runner(masks))
    assert res is not None
    kp, _z, info = res
    hips = (kp[:, J["left_hip"], 0] + kp[:, J["right_hip"], 0]) / 2
    truth = np.array([b[0] for b in bowler])
    ok = np.isfinite(hips)
    # every assigned frame is the bowler (never the look-alike); frames hidden behind the other person stay empty
    assert np.all(np.abs(hips[ok] - truth[ok]) < 1.0)
    assert info["frames_assigned"] >= 30 and info["object"] == 1 and info["objects"] == 2
    assert raw.sam_cache is not None  # cached: another candidate reuses it


def test_select_uses_sam_and_falls_back_cleanly(sam_on, monkeypatch):
    bowler, other, dets = scene()
    masks = masks_for([bowler, other])
    calls = []
    monkeypatch.setattr(ST, "available", lambda: (True, ""))

    def fake_run(video, seed_frame, runner=None):
        calls.append(video)
        return ST.SamMasks(np.array([1, 2]), masks, W, H)
    monkeypatch.setattr(ST, "run", fake_run)
    sel = TR.BowlerSelection(tap=(2, *centre(dets[2][0].kp)))
    seq = TR.select(TR.RawDetections(dets, 30.0, W, H, "cpu", video="clip.mp4"), sel)
    assert seq.sam is not None and calls == ["clip.mp4"]
    # SAM fails → the regular tracker, no SAM summary
    monkeypatch.setattr(ST, "run", lambda *a, **k: None)
    seq = TR.select(TR.RawDetections(dets, 30.0, W, H, "cpu", video="clip.mp4"), sel)
    assert seq.sam is None and np.isfinite(seq.kp[:, 0, 0]).sum() > 10
    # no video recorded on the detections → SAM never runs
    monkeypatch.setattr(ST, "run", lambda *a, **k: pytest.fail("ran without a video"))
    seq = TR.select(TR.RawDetections(dets, 30.0, W, H, "cpu"), sel)
    assert seq.sam is None


def centre(kp):
    c = TR.centroid(kp)
    return float(c[0]), float(c[1])


def test_mismatched_mask_size_and_missing_bowler_fall_back(sam_on):
    bowler, other, dets = scene()
    raw = TR.RawDetections(dets, 30.0, W * 2, H * 2, "cpu", video="clip.mp4")  # masks say 320×180
    assert ST.follow(raw, dets, 2, TR.bbox(dets[2][0].kp), N_JOINTS, runner=fake_runner(masks_for([bowler]))) is None
    raw = TR.RawDetections(dets, 30.0, W, H, "cpu", video="clip.mp4")
    only_other = masks_for([other])
    assert ST.follow(raw, dets, 2, TR.bbox(dets[2][0].kp), N_JOINTS, runner=fake_runner(only_other)) is None


def test_runner_failure_is_a_fallback(sam_on):
    _, _, dets = scene()
    raw = TR.RawDetections(dets, 30.0, W, H, "cpu", video="clip.mp4")
    assert ST.follow(raw, dets, 2, TR.bbox(dets[2][0].kp), N_JOINTS, runner=lambda cmd: 1) is None


# ───────────────────────── the runner against a stand-in sam3 package ─────────────────────────

FAKE_SAM3 = '''
import numpy as np
_LOG = []
class _Pred:
    def __init__(self, **kw):
        assert kw.get("version") == "sam3.1", kw
        self.sid = None
    def handle_request(self, req):
        _LOG.append(req["type"])
        t = req["type"]
        if t == "start_session":
            assert set(req) <= {"type", "resource_path", "session_id", "offload_video_to_cpu", "offload_state_to_cpu"}
            self.sid = "s1"; self.video = req["resource_path"]
            return {"session_id": "s1"}
        if t == "add_prompt":
            assert req["session_id"] == "s1" and isinstance(req["frame_index"], int) and req["text"] == "person"
            assert "bounding_boxes" not in req  # a box is an exemplar prompt in SAM 3, not "follow this one"
            return {"frame_index": req["frame_index"], "outputs": self._out(req["frame_index"])}
        if t == "close_session":
            return {"is_success": True}
        raise RuntimeError("invalid request type: " + t)
    def handle_stream_request(self, req):
        assert req["type"] == "propagate_in_video" and req["propagation_direction"] in ("both", "forward", "backward")
        start = req.get("start_frame_index", 0)
        for f in list(range(start, 6)) + list(range(start, -1, -1)):
            yield {"frame_index": f, "outputs": self._out(f)}
    def shutdown(self):
        pass
    def _out(self, f):
        m = np.zeros((2, 90, 160), bool)
        m[0, 20:60, 10 + 4 * f:30 + 4 * f] = True
        m[1, 20:60, 120:140] = True
        return {"out_obj_ids": np.array([3, 5]), "out_binary_masks": m, "out_probs": np.array([0.9, 0.8])}
def build_sam3_predictor(**kw):
    return _Pred(**kw)
'''


def test_runner_contract_with_stand_in_sam3(tmp_path):
    pkg = tmp_path / "fakes"
    (pkg / "sam3").mkdir(parents=True)
    (pkg / "sam3" / "__init__.py").write_text("")
    (pkg / "sam3" / "model_builder.py").write_text(FAKE_SAM3)
    (pkg / "torch").mkdir()
    (pkg / "torch" / "__init__.py").write_text(textwrap.dedent("""
        class cuda:
            @staticmethod
            def is_available():
                return True
    """))
    video = tmp_path / "clip.mp4"
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (160, 90))
    for _ in range(6):
        wr.write(np.zeros((90, 160, 3), np.uint8))
    wr.release()
    out = tmp_path / "masks.npz"
    env = {**os.environ, "PYTHONPATH": str(pkg)}
    r = subprocess.run([sys.executable, str(RUNNER), "--video", str(video), "--out", str(out), "--frame", "2",
                        "--mask_max_side", "80"], capture_output=True, text=True, env=env, timeout=120, check=False)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "BOWLIQ_SAM=ok" in r.stdout
    sm = ST.load(out)
    assert list(sm.obj_ids) == [3, 5] and sm.masks.shape == (6, 2, 45, 80) and (sm.width, sm.height) == (160, 90)
    assert sm.masks[:, 0].any(axis=(1, 2)).all() and sm.masks[:, 1].any(axis=(1, 2)).all()


def test_sam_fixes_the_case_the_regular_tracker_gets_wrong(sam_on, monkeypatch):
    """Someone runs past in the same direction just as the bowler plants into the delivery stride and stops: motion
    prediction expects the bowler to keep going, so the regular tracker follows the passer-by through the stride and
    release. SAM's masks keep the real bowler."""
    bowler = [(40 + 6 * min(f, 20) + 0.3 * max(0, f - 20), 100.0) for f in range(F)]
    other = [(40 + 6 * f - 2.0, 101.0) for f in range(F)]
    dets = [[TR.Det(person(*bowler[f]))] + ([TR.Det(person(*other[f]))] if f >= 14 else []) for f in range(F)]
    truth = np.array([b[0] for b in bowler])

    def wrong(kp):
        hips = (kp[:, J["left_hip"], 0] + kp[:, J["right_hip"], 0]) / 2
        ok = np.isfinite(hips)
        return int((ok & (np.abs(hips - truth) > 1)).sum())
    sel = TR.BowlerSelection(tap=(2, *centre(dets[2][0].kp)))
    monkeypatch.setitem(P.tracking.sam, "mode", "off")
    assert wrong(TR.select(TR.RawDetections(dets, 30.0, W, H, "cpu"), sel).kp) >= 10  # the regular tracker switches
    monkeypatch.setitem(P.tracking.sam, "mode", "auto")
    masks = masks_for([bowler, [other[f] if f >= 14 else (-500.0, -500.0) for f in range(F)]])
    monkeypatch.setattr(ST, "available", lambda: (True, ""))
    monkeypatch.setattr(ST, "run", lambda video, seed_frame, runner=None: ST.SamMasks(np.array([1, 2]), masks, W, H))
    seq = TR.select(TR.RawDetections(dets, 30.0, W, H, "cpu", video="clip.mp4"), sel)
    assert seq.sam is not None and wrong(seq.kp) == 0
