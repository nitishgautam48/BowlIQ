"""3D body reconstruction (app/pipeline/body3d): rig maths, SMPL-style body model + skinning, the GVHMR adapter
(against a synthetic body model and a faked GVHMR result file in GVHMR's real output format), post-processing and the
GLB export. GVHMR itself and the licensed SMPL-X file can't be part of the tests (see README → 3D body)."""
import types
from pathlib import Path

import numpy as np
import pytest

from app.pipeline.body3d import body_model as BM
from app.pipeline.body3d import estimators as E
from app.pipeline.body3d import mannequin, postprocess
from app.pipeline.body3d import rig as R
from app.pipeline.body3d.export import read_glb_json, write_glb

rng = np.random.default_rng(0)


# ───────────────────────────── quaternions + rig ─────────────────────────────

def test_quaternion_round_trips():
    q = R.qnorm(rng.normal(size=(50, 4)))
    assert np.allclose(np.abs(np.sum(R.from_matrix(R.to_matrix(q)) * q, -1)), 1, atol=1e-9)
    aa = rng.normal(size=(50, 3))
    assert np.allclose(R.to_axis_angle(R.from_axis_angle(aa * 0.5)), aa * 0.5, atol=1e-9)
    a, b = rng.normal(size=(50, 3)), rng.normal(size=(50, 3))
    rot = R.qrot(R.swing(a, b), a)
    assert np.allclose(rot / np.linalg.norm(rot, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True))
    assert np.allclose(R.slerp(q, q, 0.3), q)


def _h36m_motion(F=40):
    rest = R.Rig(E.H36M, E.H36M_PARENTS, np.array([[0, 0, 0]] + [np.asarray(E.REST_DIR[n]) / np.linalg.norm(E.REST_DIR[n])
                                                           * 0.3 for n in E.H36M[1:]]),
                 np.tile([0, 0, 0, 1.0], (F, 17, 1)), np.zeros((F, 3)), 50.0)
    loc = rest.local.copy()
    t = np.linspace(0, 1, F)
    loc[:, E.H36M.index("l_knee")] = R.from_axis_angle(np.stack([1.2 * t, 0 * t, 0 * t], 1))
    loc[:, E.H36M.index("r_shoulder")] = R.from_axis_angle(np.stack([0 * t, 0 * t, 2.0 * t], 1))
    loc[:, 0] = R.from_axis_angle(np.stack([0 * t, 0.6 * t, 0 * t], 1))
    rest.local = loc
    rest.trans = np.stack([0 * t, 1.0 + 0 * t, 3 * t], 1)
    return rest


def test_rig_from_positions_reproduces_the_bones():
    src = _h36m_motion()
    P3, _ = src.world()
    rig = E.rig_from_positions(P3, E.H36M, E.H36M_PARENTS, 50.0, "test")
    Q, _ = rig.world()
    for j, p in enumerate(E.H36M_PARENTS):
        if p < 0:
            continue
        a, b = P3[:, j] - P3[:, p], Q[:, j] - Q[:, p]
        cos = np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        assert np.all(cos > 0.9999), E.H36M[j]
    assert np.allclose(Q[:, 0], P3[:, 0])


# ───────────────────────────── body model ─────────────────────────────

def tiny_model(path: Path) -> Path:
    """A 24-joint SMPL-shaped model: one vertex per joint, skinned fully to it, in a T-pose-like layout."""
    J = 24
    jr = np.zeros((J, 3))
    dirs = {1: (0.1, -0.05, 0), 2: (-0.1, -0.05, 0), 3: (0, 0.1, 0), 4: (0, -0.4, 0), 5: (0, -0.4, 0), 6: (0, 0.15, 0),
            7: (0, -0.4, 0), 8: (0, -0.4, 0), 9: (0, 0.15, 0), 10: (0, -0.05, 0.1), 11: (0, -0.05, 0.1),
            12: (0, 0.15, 0), 13: (0.08, 0.1, 0), 14: (-0.08, 0.1, 0), 15: (0, 0.15, 0), 16: (0.1, 0, 0),
            17: (-0.1, 0, 0), 18: (0.25, 0, 0), 19: (-0.25, 0, 0), 20: (0.25, 0, 0), 21: (-0.25, 0, 0),
            22: (0.08, 0, 0), 23: (-0.08, 0, 0)}
    jr[0] = [0, 0.95, 0]
    for j in range(1, J):
        jr[j] = jr[BM.SMPL_PARENTS[j]] + dirs[j]
    v = jr + np.array([0, 0, 0.02])
    np.savez(path, v_template=v, shapedirs=np.zeros((J, 3, 10)), J_regressor=np.eye(J), weights=np.eye(J),
             kintree_table=np.array([[4294967295] + BM.SMPL_PARENTS[1:], list(range(J))]), f=np.array([[0, 1, 2]]))
    return path


def test_missing_body_model_says_exactly_where_it_goes(tmp_path, monkeypatch):
    monkeypatch.setattr(BM, "model_path", lambda kind: tmp_path / "body_models" / BM.FILES[kind])
    with pytest.raises(Exception) as e:
        BM.BodyModel.load("smplx")
    assert e.value.code == "BODY_MODEL_MISSING"
    assert str(tmp_path / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz") in e.value.message
    assert "smpl-x.is.tue.mpg.de" in e.value.fix


def test_skinning_follows_the_joints(tmp_path):
    m = BM.BodyModel.load("smpl", tiny_model(tmp_path / "m.npz"))
    v, jr = m.shaped(np.zeros(10))
    rig = R.Rig(BM.SMPL_NAMES, BM.SMPL_PARENTS, np.array([jr[j] - (jr[p] if p >= 0 else 0)
                                                        for j, p in enumerate(BM.SMPL_PARENTS)]),
                np.tile([0, 0, 0, 1.0], (2, 24, 1)), np.tile(jr[0], (2, 1)), 30.0)
    rig.local[1, 4] = R.from_axis_angle(np.array([np.pi / 2, 0, 0]))  # bend the left knee 90°
    pos, rot = rig.world()
    posed = BM.lbs(m, np.zeros(10), rot, pos)
    assert np.allclose(posed[0], v, atol=1e-9)  # rest pose: unchanged
    shin = posed[1, 7] - posed[1, 4]  # left ankle relative to the knee: rotated from down to back
    assert np.allclose(shin, [0, 0, -0.4], atol=1e-6)


def test_gvhmr_adapter_reads_gvhmr_results(tmp_path, monkeypatch):
    """The whole adapter path with a fake GVHMR install: our inputs go in, GVHMR's hmr4d_results.pt (its real keys)
    comes back, and the SMPL-X body is rebuilt with one constant shape."""
    torch = pytest.importorskip("torch")  # the adapter reads GVHMR's torch-saved results
    models = tmp_path / "models"
    (models / "body_models" / "smplx").mkdir(parents=True)
    tiny_model(models / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz")
    monkeypatch.setattr(BM, "model_path", lambda kind: models / "body_models" / BM.FILES[kind])
    monkeypatch.setattr(E, "model_path", BM.model_path)
    repo = tmp_path / "GVHMR"
    for f in ("tools/demo/demo.py", "inputs/checkpoints/gvhmr/gvhmr_siga24_release.ckpt",
              "inputs/checkpoints/hmr2/epoch=10-step=25000.ckpt", "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"):
        (repo / f).parent.mkdir(parents=True, exist_ok=True)
        (repo / f).write_text("x")
    monkeypatch.setattr(E, "_gvhmr_paths", lambda: (repo, "python"))
    L = 12
    seen = {}

    def fake_run(cmd, cwd, **kw):
        seen["cmd"], seen["cwd"] = cmd, cwd
        z = np.load(cmd[cmd.index("--inputs") + 1])
        seen["kp2d"], seen["box"] = z["kp2d"].shape, z["bbx_xyxy"].shape
        out = Path(cmd[cmd.index("--output_root") + 1]) / "window"
        out.mkdir(parents=True)
        p = {"global_orient": torch.zeros(L, 3), "body_pose": torch.zeros(L, 63),
             "betas": torch.randn(L, 10) * 0.01, "transl": torch.stack([torch.zeros(L), torch.zeros(L), torch.linspace(0, 2, L)], 1)}
        p["body_pose"][:, 3 * 3] = torch.linspace(0, 1.2, L)  # left knee (joint 4 → body_pose index 3) bends
        torch.save({"smpl_params_global": p, "smpl_params_incam": p, "K_fullimg": torch.eye(3)[None]}, out / "hmr4d_results.pt")
        return types.SimpleNamespace(returncode=0, stderr="", stdout="")

    monkeypatch.setattr(E.subprocess, "run", fake_run)
    est = E.GVHMREstimator()
    assert est.available()[0]
    video = tmp_path / "v.mp4"
    import cv2
    wr = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for _ in range(L):
        wr.write(np.zeros((48, 64, 3), np.uint8))
    wr.release()
    inp = E.Body3DInputs(video=video, fps=30.0, window=(0, L - 1), width=64, height=48, bbox=np.zeros((L, 4)),
                         kp2d=np.zeros((L, 17, 3)))
    raw = est.estimate(inp)
    assert seen["kp2d"] == (L, 17, 3) and seen["box"] == (L, 4) and seen["cwd"] == repo and "--static_cam" in seen["cmd"]
    assert raw.kind == "smplx" and raw.rig.n == L and len(raw.rig.names) == 22 and raw.rig.mesh is not None
    pos, _ = raw.rig.world()
    knee, ankle = BM.SMPL_NAMES.index("left_knee"), BM.SMPL_NAMES.index("left_ankle")
    shin = pos[-1, ankle] - pos[-1, knee]
    assert np.degrees(np.arccos(-shin[1] / np.linalg.norm(shin))) == pytest.approx(np.degrees(1.2), abs=0.5)
    assert raw.cam_joints.shape == (L, 22, 3)


def test_gvhmr_not_set_up_falls_back_with_the_reason(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "_gvhmr_paths", lambda: (tmp_path / "nope", "python-not-here"))
    monkeypatch.setattr(E.B3, "estimator", "gvhmr")
    est, notes = E.get_estimator()
    assert est.name == "lifted" and "GVHMR" in notes[0] and str(tmp_path / "nope") in notes[0]


# ───────────────────────────── post-processing ─────────────────────────────

def test_one_euro_removes_jitter_but_keeps_a_fast_turn():
    F = 120
    t = np.arange(F) / 100.0
    ang = np.where(t < 0.6, 0.0, np.minimum((t - 0.6) * 20.0, 2.5))  # a fast 2.5 rad turn at 20 rad/s
    clean = R.from_axis_angle(np.stack([ang, 0 * ang, 0 * ang], 1))
    noisy = R.qmul(clean, R.from_axis_angle(rng.normal(0, 0.03, (F, 3))))
    rig = R.Rig(["root"], [-1], np.zeros((1, 3)), noisy[:, None], np.zeros((F, 3)), 100.0)
    out = postprocess.smooth_rotations(rig).local[:, 0]
    err_before = R.angle_between(noisy, clean)[:55].mean()
    err_after = R.angle_between(out, clean)[:55].mean()
    assert err_after < 0.5 * err_before  # jitter on the still part halved at least
    assert R.angle_between(out[-1], clean[-1]) < 0.05  # the turn's end is reached
    half = np.argmax(R.to_axis_angle(out)[:, 0] > 1.25)
    assert abs(half - np.argmax(ang > 1.25)) <= 2  # and its timing kept (zero-lag)


def test_joint_limits_on_a_hinge_knee(tmp_path):
    m = BM.BodyModel.load("smpl", tiny_model(tmp_path / "m.npz"))
    v, jr = m.shaped(np.zeros(10))
    loc = np.tile([0, 0, 0, 1.0], (2, 24, 1))
    loc[0, 4] = R.from_axis_angle(np.array([np.radians(175), 0, 0]))  # over-flexed knee
    loc[1, 4] = R.from_axis_angle(np.array([np.radians(60), 0, np.radians(40)]))  # bent AND bent sideways
    rig = R.Rig(BM.SMPL_NAMES, BM.SMPL_PARENTS, np.array([jr[j] - (jr[p] if p >= 0 else 0)
                                                        for j, p in enumerate(BM.SMPL_PARENTS)]),
                loc, np.zeros((2, 3)), 30.0, mesh={"vertices": v})
    out, n = postprocess.apply_limits(rig)
    k = out.local[:, 4]
    assert np.degrees(R.angle_between(k[0], np.array([0, 0, 0, 1.0]))) == pytest.approx(160, abs=0.5)
    side = R.qmul(R.qconj(R.qnorm(np.concatenate([k[1, :1], [0, 0], k[1, 3:]]))), k[1])
    assert np.degrees(R.angle_between(side, np.array([0, 0, 0, 1.0]))) <= 15.5 and n >= 2


def test_feet_lock_and_ground_alignment():
    src = _h36m_motion(F=30)
    P3, _ = src.world()
    rig = E.rig_from_positions(P3, E.H36M, E.H36M_PARENTS, 30.0, "test")
    ev = {"bfc": 5, "ffc": 12, "release": 18}
    rig = postprocess.align_ground(rig, ev, "left", "right", "right")
    pos, _ = rig.world()
    fi = rig.index("l_ankle")
    # right-arm over the wicket: lands on the bowler's left of the stumps (+x when facing +z with y up)
    assert pos[ev["ffc"], fi] == pytest.approx([0.35, 0.08, -0.10], abs=1e-6)
    locked, contacts = postprocess.lock_feet(rig, ev, "left", "right", rig.n)
    lp, _ = locked.world()
    a, b = contacts["front"]
    assert np.max(np.linalg.norm(lp[a:b + 1, fi] - lp[a, fi], axis=1)) < 1e-9  # planted: no skating
    before = np.max(np.linalg.norm(pos[a:b + 1, fi] - pos[a, fi], axis=1))
    assert before > 0.1  # (it did slide before locking)
    assert np.all(np.isfinite(lp))


def test_glb_export_is_a_valid_animated_skinned_mesh(tmp_path):
    src = _h36m_motion(F=40)
    P3, _ = src.world()
    rig = E.rig_from_positions(P3, E.H36M, E.H36M_PARENTS, 50.0, "test")
    rig, place = postprocess.scale_to_height(rig, 1.85)
    rig.mesh = mannequin.build(rig, place.height_m)
    info = write_glb(tmp_path / "b.glb", rig)
    g = read_glb_json(tmp_path / "b.glb")
    assert info["bytes"] < 15 * 1024 * 1024 and info["frames"] == 40
    prim = g["meshes"][0]["primitives"][0]
    nv = g["accessors"][prim["attributes"]["POSITION"]]["count"]
    assert nv == len(rig.mesh["vertices"]) and g["accessors"][prim["attributes"]["JOINTS_0"]]["count"] == nv
    assert len(g["skins"][0]["joints"]) == 17 and g["accessors"][g["skins"][0]["inverseBindMatrices"]]["count"] == 17
    ch = g["animations"][0]["channels"]
    assert {c["target"]["path"] for c in ch} == {"rotation", "translation"}
    t = g["accessors"][g["animations"][0]["samplers"][0]["input"]]
    assert t["max"][0] == pytest.approx(39 / 50.0, abs=1e-6)
    assert postprocess.standing_height(rig) == pytest.approx(1.85, rel=0.15)  # mannequin built to the height


def test_scale_refuses_a_height_in_centimetres():
    """Regression: the bowler's height reached the 3D stage in cm (183) and built a 183 m body."""
    src = _h36m_motion(F=5)
    P3, _ = src.world()
    rig = E.rig_from_positions(P3, E.H36M, E.H36M_PARENTS, 50.0, "test")
    with pytest.raises(ValueError, match="metres"):
        postprocess.scale_to_height(rig, 183.0)
    scaled, place = postprocess.scale_to_height(rig, 1.83)
    assert postprocess.standing_height(scaled) == pytest.approx(1.83, rel=1e-6) and place.height_source == "your height"



def test_over_the_wicket_side_matches_the_body():
    """The landing foot must be on the side of the stumps away from the bowling arm (over the wicket), judged from the
    body itself: the bowling shoulder is between the body and the stumps (x = 0)."""
    src = _h36m_motion(F=30)
    P3, _ = src.world()
    for arm in ("right", "left"):
        rig = E.rig_from_positions(P3, E.H36M, E.H36M_PARENTS, 30.0, "test")
        ev = {"bfc": 5, "ffc": 12, "release": 18}
        front = "left" if arm == "right" else "right"
        rig = postprocess.align_ground(rig, ev, front, "right" if front == "left" else "left", arm)
        pos, _ = rig.world()
        land_x = pos[ev["ffc"], rig.index(f"{front[0]}_ankle")][0]
        assert (land_x > 0) == (arm == "right")
