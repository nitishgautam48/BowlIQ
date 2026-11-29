"""Session analytics on synthetic data with known answers (no video, no models)."""
from datetime import date, timedelta

import numpy as np
import pytest

from app.analytics import (action_type, com, consistency, fatigue, kinematic_sequence, pace_model, phases, summary,
                           workload)
from app.analytics.trace import HJ, DeliveryTrace, load_trace, save_trace
from app.pipeline.smooth import smooth_pose
from app.pipeline.types import N_JOINTS, DeliveryEvents, EventResult, J, Scale
from tests.synthetic import synth_pose

FPS = 100.0


def _trace_from_synth(**kw) -> tuple[DeliveryTrace, object]:
    pose, truth = synth_pose(**kw)
    kin = smooth_pose(pose, bowling_arm="right", direction="left_to_right")
    tr = DeliveryTrace(fps=kin.fps, xy=kin.xy, vis=kin.vis, valid=kin.valid,
                       events={"bfc": truth.bfc, "ffc": truth.ffc, "release": truth.release},
                       body_height_px=1.8 * 260.0, metres_per_pixel=1 / 260.0)
    return tr, truth


def _sig(t, t0, width=0.02):
    return 1 / (1 + np.exp(-(t - t0) / width))


def _rotating_trace(tp, tt, ts, ta, n=120) -> DeliveryTrace:
    """Pelvis yaw, trunk flexion, shoulder yaw and arm angle each make one smooth 90° turn, steepest at the given
    times (seconds): their angular-velocity peaks are exactly there."""
    t = np.arange(n) / FPS
    xy = np.zeros((n, N_JOINTS, 2))
    pel = np.radians(90 * _sig(t, tp))
    sh = np.radians(90 * _sig(t, ts))
    tr_ = np.radians(60 * _sig(t, tt))
    arm = np.radians(180 * _sig(t, ta))
    xy[:, J["left_hip"]] = np.stack([-10 * np.cos(pel), np.zeros(n)], 1)
    xy[:, J["right_hip"]] = np.stack([10 * np.cos(pel), np.zeros(n)], 1)
    mid_sh = np.stack([60 * np.sin(tr_), 60 * np.cos(tr_)], 1)
    xy[:, J["left_shoulder"]] = mid_sh - [15, 0]
    xy[:, J["right_shoulder"]] = mid_sh + [15, 0]
    xy[:, J["right_wrist"]] = xy[:, J["right_shoulder"]] + np.stack([50 * np.sin(arm), 50 * np.cos(arm)], 1)
    xyz = np.zeros((n, 17, 3))  # camera coords: y down, z away (j3 flips both)
    xyz[:, HJ["l_hip"]] = np.stack([-10 * np.cos(pel), np.zeros(n), 10 * np.sin(pel)], 1)
    xyz[:, HJ["r_hip"]] = np.stack([10 * np.cos(pel), np.zeros(n), -10 * np.sin(pel)], 1)
    xyz[:, HJ["l_shoulder"]] = np.stack([-15 * np.cos(sh), -60 * np.ones(n), 15 * np.sin(sh)], 1)
    xyz[:, HJ["r_shoulder"]] = np.stack([15 * np.cos(sh), -60 * np.ones(n), -15 * np.sin(sh)], 1)
    return DeliveryTrace(fps=FPS, xy=xy, vis=np.ones((n, N_JOINTS)), valid=np.ones((n, N_JOINTS), bool),
                         events={"bfc": 20, "ffc": 50, "release": 100}, body_height_px=180.0, xyz=xyz)


# ───────────────────────────── 1. kinematic sequence ─────────────────────────────

def test_proximal_to_distal_sequence_scores_100_and_peaks_land_where_built():
    tr = _rotating_trace(tp=0.55, tt=0.65, ts=0.75, ta=0.90)
    r = kinematic_sequence.analyse(tr)
    assert r["order"] == ["pelvis", "trunk", "shoulders", "arm"] and r["score"] == 100 and r["proximal_to_distal"]
    for k, t in (("pelvis", 0.55), ("trunk", 0.65), ("shoulders", 0.75), ("arm", 0.90)):
        assert r["segments"][k]["peak_ms_from_ffc"] == pytest.approx((t - 0.50) * 1000, abs=15)


def test_out_of_order_sequence_scores_lower():
    r = kinematic_sequence.analyse(_rotating_trace(tp=0.85, tt=0.65, ts=0.55, ta=0.90))
    assert r["score"] < 100 and r["order"][0] == "shoulders"


def test_without_3d_only_trunk_and_arm_are_timed_low_confidence():
    tr = _rotating_trace(0.55, 0.65, 0.75, 0.90)
    tr.xyz = None
    r = kinematic_sequence.analyse(tr)
    assert set(r["segments"]) == {"trunk", "arm"} and r["confidence"] == "Low"


# ───────────────────────────── 2. centre of mass ─────────────────────────────

def test_segment_masses_sum_to_one():
    assert sum(s[3] for s in com.SEGMENTS) == pytest.approx(1.0, abs=1e-4)


def test_com_velocity_and_braking_ratio():
    tr, truth = _trace_from_synth(fps=FPS, n=132, bfc=62, ffc=82, release=94)
    n = tr.n
    v = np.where(np.arange(n) < truth.ffc, 5.0, np.linspace(5.0, 2.0, n))  # m/s; braking after FFC
    v[truth.ffc:] = np.linspace(5.0, 2.0, n - truth.ffc)
    x = np.cumsum(v / FPS) * 260.0  # px
    still = tr.xy.copy()
    still[..., 0] -= still[..., 0].mean(axis=0, keepdims=True)[..., :1] * 0 + np.nanmean(still[..., 0], axis=1)[:, None]
    tr.xy = still + np.stack([x, np.zeros(n)], 1)[:, None, :]
    r = com.analyse(tr)
    assert r["unit"] == "m/s"
    assert r["bfc"]["forward"] == pytest.approx(5.0, abs=0.4)
    want = (v[truth.ffc] - v[truth.release]) / v[truth.ffc]
    assert r["braking_ratio"] == pytest.approx(want, abs=0.08)


# ───────────────────────────── 3. action type ─────────────────────────────

@pytest.mark.parametrize("sh,hip,scr,want", [(15, 20, 10, "side-on"), (45, 50, 5, "semi-open"), (75, 70, 5, "front-on"),
                                              (20, 70, 5, "mixed"), (20, 25, 35, "mixed")])
def test_portus_classification(sh, hip, scr, want):
    assert action_type.classify(sh, hip, scr)[0] == want


def test_action_type_from_3d_alignment():
    n = 60
    xyz = np.zeros((n, 17, 3))
    a = np.radians(20)  # shoulders 20° off the line of the pitch (x axis) → side-on
    xyz[:, HJ["l_shoulder"]] = [-15 * np.cos(a), -60, 15 * np.sin(a)]
    xyz[:, HJ["r_shoulder"]] = [15 * np.cos(a), -60, -15 * np.sin(a)]
    xyz[:, HJ["l_hip"]] = [-10, 0, 0]
    xyz[:, HJ["r_hip"]] = [10, 0, 0]
    xyz[:, HJ["l_ankle"]] = [40, 90, 0]  # front (left) foot ahead along +x at FFC
    xyz[:, HJ["r_ankle"]] = [-40, 90, 0]
    tr = DeliveryTrace(fps=FPS, xy=np.zeros((n, N_JOINTS, 2)), vis=np.ones((n, N_JOINTS)),
                       valid=np.ones((n, N_JOINTS), bool), events={"bfc": 10, "ffc": 30, "release": 45},
                       body_height_px=180.0, xyz=xyz)
    r = action_type.analyse(tr)
    assert r["type"] == "side-on" and r["shoulder_alignment_bfc"] == pytest.approx(20, abs=0.5)
    assert r["hip_alignment_bfc"] == pytest.approx(0, abs=0.5) and r["source"] == "3D lifted"


# ───────────────────────────── 4. phases ─────────────────────────────

def test_phase_durations_on_a_synthetic_delivery():
    tr, truth = _trace_from_synth(fps=FPS, n=132, bfc=62, ffc=82, release=94)
    r = phases.analyse(tr)
    assert r["delivery_stride_ms"] == pytest.approx((truth.ffc - truth.bfc) / FPS * 1000)
    assert r["front_foot_contact_ms"] == pytest.approx((truth.release - truth.ffc) / FPS * 1000)
    assert r["runup_strides_found"] >= 1 and r["gather_ms"] > 0


# ───────────────────────────── 5. consistency ─────────────────────────────

def test_metric_stats_and_release_scatter():
    rows = [{"a": 10.0, "b": 100.0}, {"a": 12.0, "b": 101.0}, {"a": 14.0, "b": 99.0}]
    st = consistency.metric_stats(rows)
    assert st["a"]["mean"] == 12 and st["a"]["sd"] == pytest.approx(2.0) and st["a"]["cv_pct"] == pytest.approx(16.7, abs=0.1)
    sc = consistency.release_scatter([(5, 110), (6, 112), (4, 108)])
    assert sc["mean"] == [5.0, 110.0] and sc["sd"][1] == pytest.approx(2.0)


def test_dtw_ignores_timing_but_sees_shape():
    t = np.linspace(0, 1, 40)
    a = np.stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), t], 1)
    slow = np.stack([np.sin(2 * np.pi * t ** 1.3), np.cos(2 * np.pi * t ** 1.3), t ** 1.3], 1)  # same path, other timing
    other = a * [1.0, 0.3, 1.0]
    assert consistency.dtw(a, a) == 0
    assert consistency.dtw(a, slow) < 0.25 * consistency.dtw(a, other)


def test_repeatability_identical_deliveries_score_100():
    tr, _ = _trace_from_synth(fps=FPS, n=132, bfc=62, ffc=82, release=94)
    r = consistency.repeatability([tr, tr, tr])
    assert r["mean_dtw_bh"] == 0 and r["score"] == 100 and r["pairs"] == 3


def test_anomaly_needs_several_metrics_off():
    rng = np.random.default_rng(0)
    rows = [{k: 50 + rng.normal(0, 1) for k in "abcd"} for _ in range(10)]
    rows[4] = {"a": 70.0, "b": 70.0, "c": 70.0, "d": 50.0}
    rows[7]["a"] = 70.0  # only one metric off: not an anomaly
    out = consistency.anomalies(rows, [f"d{i}" for i in range(10)])
    assert [a["delivery"] for a in out] == ["d4"]


# ───────────────────────────── 6. fatigue ─────────────────────────────

def test_fatigue_flags_a_real_decline_only():
    rng = np.random.default_rng(1)
    balls = list(range(1, 31))
    speeds = [130 - 0.3 * b + rng.normal(0, 0.8) for b in balls]
    flat = [{"knee": 170 + rng.normal(0, 2)} for _ in balls]
    out = fatigue.analyse(balls, flat, speeds)
    assert out["ball_speed"]["flagged"] and out["ball_speed"]["direction"] == "falling"
    assert not out["metrics"]["knee"]["flagged"] and out["flags"][0]["metric"] == "ball_speed_kmh"


# ───────────────────────────── 7. workload ─────────────────────────────

def test_workload_weekly_totals_and_spike():
    today = date(2026, 11, 26)  # a Thursday
    mon = today - timedelta(days=today.weekday())
    sessions = [{"id": f"s{i}", "date": mon - timedelta(weeks=w), "balls": 30} for i, w in enumerate((1, 2, 3))]
    sessions += [{"id": "now1", "date": mon, "balls": 60}, {"id": "now2", "date": mon + timedelta(days=2), "balls": 60}]
    r = workload.analyse(sessions, today=today, weeks=6)
    assert r["weekly"][-1]["balls"] == 120 and r["weekly"][-2]["balls"] == 30 and r["weekly"][0]["balls"] == 0
    assert r["acwr"] == pytest.approx(120 / ((30 * 3 + 120) / 4), abs=0.01) and r["flags"]


# ───────────────────────────── 8. pace model ─────────────────────────────

def test_pace_model_needs_100_deliveries():
    r = pace_model.analyse([{"session_id": "a", "speed": 120.0, "metrics": {"x": 1.0}}] * 50)
    assert not r["active"] and "100" in r["reason"]


def test_pace_model_finds_the_relationship_that_holds_across_sessions():
    rng = np.random.default_rng(2)
    rows = []
    for s in range(5):
        for _ in range(30):
            knee = rng.normal(165, 6)
            noise_metric = rng.normal(50, 5)
            rows.append({"session_id": f"s{s}", "speed": 120 + 0.4 * (knee - 165) + rng.normal(0, 1) + s * 0.5,
                         "metrics": {"front_knee_angle_release": knee, "noise": noise_metric}})
    r = pace_model.analyse(rows)
    assert r["active"] and r["ridge"]["loso_r2"] > 0.3
    rel = {d["metric"]: d for d in r["ridge"]["relationships"]}
    assert "front_knee_angle_release" in rel and rel["front_knee_angle_release"]["kmh_per_sd"] > 1.5
    assert "noise" not in rel


# ───────────────────────────── trace + summary ─────────────────────────────

def test_trace_round_trip(tmp_path):
    pose, truth = synth_pose(fps=FPS, n=132, bfc=62, ffc=82, release=94)
    kin = smooth_pose(pose, bowling_arm="right", direction="left_to_right")
    ev = DeliveryEvents(EventResult("BFC", truth.bfc, "High", "", 1), EventResult("FFC", truth.ffc, "High", "", 1),
                        EventResult("release", truth.release, "High", "", 1))
    sc = Scale(body_height_px=470.0, frame=0, metres_per_pixel=0.0038, method="height", rel_uncertainty=0.03)
    save_trace(tmp_path / "t.npz", kin, ev, sc, "side-on", np.zeros((kin.n, 17, 3)))
    tr = load_trace(tmp_path / "t.npz")
    assert tr.events == {"bfc": truth.bfc, "ffc": truth.ffc, "release": truth.release} and tr.has_3d
    assert np.allclose(tr.xy, kin.xy, equal_nan=True) and tr.metres_per_pixel == pytest.approx(0.0038)


def _result(i, speed, knee, stride):
    return {"id": f"a{i}", "ball_speed": {"value_kmh": speed},
            "metrics": [{"key": "front_knee_flexion_ffc_to_release", "name": "Front knee flexion", "value": knee,
                         "unit": "°", "status": "outside" if knee >= 10 else "in_range", "confidence": "High",
                         "view": "side-on"},
                        {"key": "stride_length_pct_height", "name": "Stride length", "value": stride, "unit": "% height",
                         "status": "in_range" if 75 <= stride <= 85 else "outside", "confidence": "High",
                         "view": "side-on"}]}


def test_session_summary_uses_medians_for_fixes_and_shares_for_strengths():
    dels = [{"id": f"d{i}", "number": i + 1, "result": _result(i, 120 + i, k, s), "analytics": {}, "trace": None}
            for i, (k, s) in enumerate([(18, 80), (20, 79), (4, 81), (22, 80), (19, 82)])]
    out = summary.build(dels, [])
    assert out["deliveries"] == 5 and out["best_ball"]["number"] == 5
    assert out["metrics"]["front_knee_flexion_ffc_to_release"]["median"] == 19
    fix = out["fixes"][0]
    assert fix["metric"] == "front_knee_flexion_ffc_to_release" and fix["balls_outside"] == 4 and fix["pattern"] == "consistent"
    assert any(s["metric"] == "stride_length_pct_height" for s in out["strengths"])


def test_low_frame_rate_makes_the_sequence_low_confidence():
    tr = _rotating_trace(0.55, 0.65, 0.75, 0.90)
    tr.fps = 30.0
    r = kinematic_sequence.analyse(tr)
    assert r["confidence"] == "Low" and "30 fps" in r["reason"]
