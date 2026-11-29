"""Two-camera Measured 3D on synthetic cameras with known answers: calibration from pitch markings, Pose2Sim
triangulation, the measured body's knee angle, sub-frame sync refinement and (slow) OpenSim IK through Pose2Sim."""
import numpy as np
import pytest

from app.pipeline.body3d import twocam as T
from app.pipeline.body3d.metrics3d import _angle

rng = np.random.default_rng(3)
W, H = 1280, 720


def look_at(cam_pos, target, f):
    z = np.asarray(target, float) - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, -1.0, 0])  # image x
    x /= np.linalg.norm(x)
    y = np.cross(z, x)  # image y (down)
    Rm = np.stack([x, y, z])
    return {"K": [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], "R": Rm.tolist(), "t": (-Rm @ cam_pos).tolist(),
            "dist": [0, 0, 0, 0, 0], "size": [W, H]}


SIDE = look_at(np.array([14.0, 1.3, 0.5]), [0, 1.0, 0.5], 1500.0)
FRONT = look_at(np.array([0.3, 1.6, 23.5]), [0, 1.0, 0.0], 2400.0)


def project(cam, X, noise=0.0):
    P = T.projection(cam)
    Xh = np.concatenate([X, np.ones(X.shape[:-1] + (1,))], -1)
    p = Xh @ P.T
    return p[..., :2] / p[..., 2:3] + rng.normal(0, noise, p[..., :2].shape) if noise else p[..., :2] / p[..., 2:3]


def bowler(F=60, fps=60.0):
    """COCO-17 joints (F, 17, 3): running down the pitch (+z), front (left) knee flexing from 175° to 150°."""
    t = np.arange(F) / fps
    root = np.stack([0.1 * np.ones(F), 1.0 * np.ones(F), -2.0 + 4.0 * t], 1)
    flex = np.radians(5 + 25 * t / t[-1])  # left knee bend from straight
    X = np.zeros((F, 17, 3))
    idx = {n: i for i, n in enumerate(T.COCO)}

    def put(n, p):
        X[:, idx[n]] = p
    lh, rh = root + [0.12, 0, 0], root + [-0.12, 0, 0]
    put("left_hip", lh)
    put("right_hip", rh)
    lk = lh + [0, -0.45, 0.05]
    put("left_knee", lk)
    put("left_ankle", lk + np.stack([0 * t, -0.43 * np.cos(flex), -0.43 * np.sin(flex)], 1))
    rk = rh + [0, -0.44, -0.1]
    put("right_knee", rk)
    put("right_ankle", rk + [0, -0.42, -0.08])
    sh = root + [0, 0.5, 0.1]
    put("left_shoulder", sh + [0.19, 0, 0])
    put("right_shoulder", sh + [-0.19, 0, 0])
    put("left_elbow", sh + [0.22, -0.28, 0.05])
    put("left_wrist", sh + [0.24, -0.52, 0.15])
    arm = np.radians(360 * t / t[-1])
    put("right_elbow", sh + [-0.2, 0, 0] + np.stack([0 * t, 0.3 * np.cos(arm), 0.3 * np.sin(arm)], 1))
    put("right_wrist", sh + [-0.21, 0, 0] + np.stack([0 * t, 0.57 * np.cos(arm), 0.57 * np.sin(arm)], 1))
    put("nose", sh + [0, 0.22, 0.08])
    for n, d in (("left_eye", [0.03, 0.25, 0.06]), ("right_eye", [-0.03, 0.25, 0.06]), ("left_ear", [0.07, 0.22, 0.0]),
                 ("right_ear", [-0.07, 0.22, 0.0])):
        put(n, sh + d)
    i = {n: k for k, n in enumerate(T.COCO)}
    return X, _angle(X[:, i["left_hip"]], X[:, i["left_knee"]], X[:, i["left_ankle"]])  # the true knee angle


def _calibrated(cam, noise=0.3):
    names = list(T.PITCH_LANDMARKS)
    W3 = np.array([T.PITCH_LANDMARKS[n] for n in names])
    pts = project(cam, W3, noise)
    vis = [(n, p) for n, p in zip(names, pts, strict=True) if 0 <= p[0] < W and 0 <= p[1] < H]
    return T.calibrate_from_points({n: list(p) for n, p in vis}, (W, H))


def test_calibration_from_pitch_markings_recovers_the_cameras():
    for truth in (SIDE, FRONT):
        cal = _calibrated(truth)
        c_true = -np.array(truth["R"]).T @ np.array(truth["t"])
        c_est = -np.array(cal["R"]).T @ np.array(cal["t"])
        assert cal["reprojection_px"] < 1.0
        assert np.linalg.norm(c_true - c_est) < 0.25, (c_true, c_est)
        assert cal["K"][0][0] == pytest.approx(truth["K"][0][0], rel=0.05)


def test_calibration_needs_a_stump_top():
    flat = {n: [100.0 + i, 200.0] for i, n in enumerate(T.PITCH_LANDMARKS) if n.endswith(("base", "back", "left", "right"))
            and "top" not in n}
    with pytest.raises(ValueError, match="stump top"):
        T.calibrate_from_points(flat, (W, H))


def test_triangulation_and_measured_knee_angle():
    X, knee_true = bowler()
    cams = [_calibrated(SIDE), _calibrated(FRONT)]
    kp = [np.concatenate([project(c, X, 0.5), np.ones(X.shape[:2] + (1,))], -1) for c in (SIDE, FRONT)]
    Xt, err, engine = T.triangulate(cams, kp)
    assert engine.startswith(("Pose2Sim", "built-in DLT")) and np.nanmedian(err) < 2.0
    assert np.nanmedian(np.linalg.norm(Xt - X, axis=-1)) < 0.03  # 3 cm (calibration from clicked markings)
    i = {n: k for k, n in enumerate(T.COCO)}
    knee = _angle(Xt[:, i["left_hip"]], Xt[:, i["left_knee"]], Xt[:, i["left_ankle"]])
    assert np.max(np.abs(knee - knee_true)) < 4.0  # 0.5 px keypoint noise on short segments


def test_measured_body_with_different_frame_rates_and_offset():
    X, knee_true = bowler(F=60, fps=60.0)
    cal = {"cameras": {"side": _calibrated(SIDE), "front": _calibrated(FRONT)}}
    side = project(SIDE, X, 0.4)
    # the front phone runs at 30 fps and started 0.25 s later: front_t = side_t - 0.25
    fX = X[::2]
    front = project(FRONT, fX, 0.4)
    ones_s, ones_f = np.ones(side.shape[:2]), np.ones(front.shape[:2])
    front_full = np.full((len(front) + 8, 17, 2), np.nan)
    front_full[: len(front)] = front  # the front clip ends later; frames padded with nothing
    vis_f = np.zeros(front_full.shape[:2])
    vis_f[: len(front)] = ones_f
    # shift: side frame k (t = k/60) ↔ front time t + offset; with offset 0 the frames match exactly
    raw = T.measured_body(side, ones_s, front_full, vis_f, 60.0, 30.0, 0.0, cal, (0, 57))
    assert raw.kind == "measured" and raw.label == "Measured 3D"
    assert raw.rig.meta["triangulation"].startswith(("Pose2Sim", "built-in DLT"))  # Pose2Sim is optional
    pos, _ = raw.rig.world()
    names = raw.rig.names
    knee = _angle(pos[:, names.index("l_hip")], pos[:, names.index("l_knee")], pos[:, names.index("l_ankle")])
    assert np.nanmax(np.abs(knee - knee_true[:58])) < 4.0
    assert raw.cam_joints.shape == (58, 17, 3) and np.nanmedian(raw.cam_joints[..., 2]) > 5  # in front of the camera


def test_sync_refinement_finds_a_sub_frame_offset():
    true = 0.0137
    t = np.arange(0, 3, 1 / 60)
    sig = np.exp(-((t - 1.5) / 0.05) ** 2) + 0.4 * np.exp(-((t - 1.8) / 0.08) ** 2)
    f = lambda tt: np.interp(tt, t, sig)  # noqa: E731

    def corr(off):
        a = f(t[30:150])
        b = f(t[30:150] - (off - true))
        return float(np.corrcoef(a, b)[0, 1])
    off, c = T.refine_offset(corr, coarse=0.0, window_s=0.05)
    assert abs(off - true) <= 0.0015 and c > 0.99


@pytest.mark.slow
def test_opensim_ik_through_pose2sim_recovers_the_model_s_own_angles():
    """Markers generated FROM Pose2Sim's OpenSim model with a known knee flexion (10° → 40°), converted to the pitch
    frame, written as TRC, scaled and solved by IK: the flexion comes back (within 6°: the Neck marker is
    approximated as mid-shoulders, as in the COCO-17 pipeline)."""
    opensim = pytest.importorskip("opensim")
    from pathlib import Path

    import Pose2Sim
    from Pose2Sim.kinematics import get_markers_path, get_model_path
    setup = Path(Pose2Sim.__file__).parent / "OpenSim_Setup"
    m = opensim.Model(str(get_model_path(False, setup)))
    m.set_MarkerSet(opensim.MarkerSet(str(get_markers_path("COCO_17", setup))))
    st = m.initSystem()
    names = [m.getMarkerSet().get(i).getName() for i in range(m.getMarkerSet().getSize())]
    coords = m.getCoordinateSet()
    F = 30
    truth = np.linspace(10, 40, F)
    Xo = np.zeros((F, len(names), 3))
    for f in range(F):
        for c in range(coords.getSize()):
            coords.get(c).setValue(st, 0.0, False)
        coords.get("pelvis_ty").setValue(st, 0.95, False)
        coords.get("pelvis_tx").setValue(st, 0.05 * f, False)
        coords.get("knee_angle_l").setValue(st, np.radians(truth[f]), False)
        m.assemble(st)
        m.realizePosition(st)
        for i, nm in enumerate(names):
            p = m.getMarkerSet().get(nm).getLocationInGround(st)
            Xo[f, i] = [p.get(0), p.get(1), p.get(2)]
    X = np.zeros((F, 17, 3))
    for osim, coco in T.TRC_MARKERS.items():
        p = Xo[:, names.index(osim)]
        X[:, T.COCO.index(coco)] = np.stack([-p[:, 2], p[:, 1], p[:, 0]], 1)  # OpenSim frame → pitch frame
    for c in ("left_eye", "right_eye", "left_ear", "right_ear"):
        X[:, T.COCO.index(c)] = X[:, T.COCO.index("nose")]
    out = T.opensim_ik(X, 60.0, height_m=1.75)
    assert out is not None and len(out["knee_angle_l"]) == F
    assert np.max(np.abs(np.array(out["knee_angle_l"]) - truth)) < 6.0


def _render_board(cam, pattern=(9, 6), sq=0.05, poses=None):
    """Images of a checkerboard (inner corners pattern) seen by cam at board poses (rvec, tvec in camera frame)."""
    import cv2
    cols, rows = pattern[0] + 1, pattern[1] + 1
    px = 40
    tex = np.zeros((rows * px, cols * px), np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                tex[r * px:(r + 1) * px, c * px:(c + 1) * px] = 255
    tex = cv2.copyMakeBorder(tex, px, px, px, px, cv2.BORDER_CONSTANT, value=255)
    K = np.array(cam["K"])
    imgs = []
    for rv, tv in poses:
        src = np.float32([[px, px], [px + cols * px, px], [px + cols * px, px + rows * px], [px, px + rows * px]])
        obj = np.float32([[-sq, -sq, 0], [(cols - 1) * sq, -sq, 0], [(cols - 1) * sq, (rows - 1) * sq, 0],
                          [-sq, (rows - 1) * sq, 0]])
        dst, _ = cv2.projectPoints(obj, np.array(rv, float), np.array(tv, float), K, np.zeros(5))
        Hm = cv2.getPerspectiveTransform(src, dst.reshape(4, 2).astype(np.float32))
        img = cv2.warpPerspective(tex, Hm, (W, H), borderValue=110)
        imgs.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return imgs


def test_checkerboard_intrinsics_and_board_pose():
    cam = {"K": [[1100, 0, W / 2], [0, 1100, H / 2], [0, 0, 1]]}
    poses = [((0.3 * np.sin(k), 0.4 * np.cos(k), 0.1 * k), (-0.2 + 0.05 * k, -0.15, 1.6 + 0.1 * k)) for k in range(8)]
    K, dist, rms = T.calibrate_checkerboard(_render_board(cam, poses=poses), (9, 6), 0.05)
    assert rms < 1.0 and K[0, 0] == pytest.approx(1100, rel=0.03)
    flat = _render_board(cam, poses=[((1.2, 0.0, 0.0), (-0.2, -0.1, 1.8))])[0]
    pose = T.board_pose(flat, K, dist, (9, 6), 0.05, (W, H))
    import cv2
    # the corner numbering can start at either end of the board, so compare what doesn't depend on it: the camera's
    # height above the board plane (world y = 0)
    Rt = cv2.Rodrigues(np.array([1.2, 0.0, 0.0]))[0]
    true_h = abs(Rt[:, 2] @ np.array([-0.2, -0.1, 1.8]))
    C = -np.array(pose["R"]).T @ np.array(pose["t"])
    assert pose["reprojection_px"] < 1.0 and abs(C[1]) == pytest.approx(true_h, rel=0.03)
