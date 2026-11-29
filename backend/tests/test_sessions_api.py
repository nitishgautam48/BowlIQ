"""Sessions end to end through the API: profile, session CRUD, long-video upload (segmentation stubbed to known spans,
the real per-delivery pipeline), progress, per-delivery results, summary, delivery editing, workload, trends, the pace
model — and the existing endpoints still working on session deliveries. Plus the v2 → v3 database migration."""
import shutil
import subprocess
import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlmodel import SQLModel

from app.main import app
from app.models import db
from app.sessions import segment
from tests.apiclient import API, OTHER, SAMPLE, ensure_sample, headers

FFMPEG, FFPROBE = shutil.which("ffmpeg") or "ffmpeg", shutil.which("ffprobe") or "ffprobe"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def session_video(tmp_path_factory):
    ensure_sample()
    d = tmp_path_factory.mktemp("sess")
    lst = d / "l.txt"
    lst.write_text(f"file '{SAMPLE}'\nfile '{SAMPLE}'\n")
    out = d / "session.mp4"
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(out)], check=True)
    dur = float(subprocess.check_output([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                         str(SAMPLE)]).decode())
    return out, dur


def _wait(client, sid, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = client.get(f"{API}/sessions/{sid}/progress", headers=headers()).json()
        if p["status"] in ("ready", "failed") and (p["job"] is None or p["job"]["status"] in ("done", "failed")):
            return p
        time.sleep(0.5)
    raise AssertionError("session did not finish")


@pytest.fixture(scope="module")
def processed(client, session_video, monkeypatch_module):
    video, dur = session_video
    monkeypatch_module.setattr(segment, "segment_video", lambda src, work, duration, progress=None: [
        segment.Found(release_s=0.87, runup_start_s=0.0, end_s=dur, clip_start_s=0.0, clip_end_s=dur,
                      confidence="High", reason="test", track=0),
        segment.Found(release_s=dur + 0.87, runup_start_s=dur, end_s=2 * dur, clip_start_s=dur, clip_end_s=2 * dur,
                      confidence="High", reason="test", track=0)])
    assert client.put(f"{API}/profile", json={"name": "Session Tester", "height_cm": 180, "bowling_arm": "right",
                                              "bowling_type": "fast", "level": "club", "goal": "pace"},
                      headers=headers()).status_code == 200
    s = client.post(f"{API}/sessions", json={"date": "2026-11-20", "type": "nets", "notes": "test"}, headers=headers())
    assert s.status_code == 201, s.text
    sid = s.json()["id"]
    with open(video, "rb") as f:
        r = client.post(f"{API}/sessions/{sid}/upload", files={"video": ("session.mp4", f, "video/mp4")}, headers=headers())
    assert r.status_code == 200, r.text
    return sid, _wait(client, sid)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_profile_round_trip(client, processed):
    p = client.get(f"{API}/profile", headers=headers()).json()
    assert p["name"] == "Session Tester" and p["height_cm"] == 180 and p["bowling_type"] == "fast"
    assert client.put(f"{API}/profile", json={"name": "x", "height_cm": 400}, headers=headers()).status_code == 422


def test_upload_segments_and_analyses_every_delivery(client, processed):
    _sid, prog = processed
    assert prog["status"] == "ready" and prog["job"]["status"] == "done"
    ds = prog["deliveries"]
    assert [d["number"] for d in ds] == [1, 2] and all(d["status"] == "done" and d["analysis_id"] for d in ds), ds
    # each delivery is an ordinary analysis: the existing endpoints work on it
    aid = ds[0]["analysis_id"]
    assert client.get(f"{API}/analysis/{aid}", headers=headers()).json()["bowler_name"] == "Session Tester"
    assert client.get(f"{API}/analysis/{aid}/keypoints", headers=headers()).status_code == 200
    assert any(x["id"] == aid for x in client.get(f"{API}/deliveries", headers=headers()).json())


def test_delivery_detail_has_result_and_analytics(client, processed):
    sid, prog = processed
    d = client.get(f"{API}/sessions/{sid}/deliveries/{prog['deliveries'][0]['id']}", headers=headers()).json()
    assert d["result"]["events"]["release"]["frame"] > 0
    a = d["analytics"]
    assert a["available"] and {"kinematic_sequence", "com", "action_type", "phases"} <= set(a)
    assert a["phases"]["delivery_stride_ms"] > 0 and a["com"]["unit"] == "m/s"


def test_session_summary(client, processed):
    sid, _ = processed
    s = client.get(f"{API}/sessions/{sid}/summary", headers=headers()).json()
    assert s["ready"] and s["deliveries"] == 2 and s["session"]["id"] == sid
    assert s["best_ball"]["number"] in (1, 2)
    assert "stride_length_pct_height" in s["metrics"] and s["metrics"]["stride_length_pct_height"]["n"] == 2
    assert {"score", "metrics", "release_point", "repeatability", "anomalies"} <= set(s["consistency"])
    assert s["consistency"]["repeatability"]["mean_dtw_bh"] < 0.05  # the same clip twice: near-identical actions
    assert isinstance(s["fixes"], list) and len(s["fixes"]) <= 3 and "flags" in s["fatigue"]


def test_other_users_cant_see_the_session(client, processed):
    sid, _ = processed
    assert client.get(f"{API}/sessions/{sid}", headers=headers(OTHER)).status_code == 404
    assert client.get(f"{API}/sessions/{sid}/summary", headers=headers(OTHER)).status_code == 404
    assert sid not in [x["id"] for x in client.get(f"{API}/sessions", headers=headers(OTHER)).json()]


def test_workload_trends_and_pace_model(client, processed):
    sid, _ = processed
    w = client.get(f"{API}/workload", headers=headers()).json()
    assert any(x["id"] == sid and x["balls"] == 2 for x in w["sessions"]) and len(w["weekly"]) == 12
    t = client.get(f"{API}/trends/stride_length_pct_height", headers=headers()).json()
    # other test modules may add sessions for the same user: check only this one
    mine = [x for x in t["sessions"] if x["session_id"] == sid]
    assert len([q for q in t["points"] if q["session_id"] == sid]) == 2 and mine[0]["n"] == 2 and t["unit"] == "% height"
    pm = client.get(f"{API}/pace-model", headers=headers()).json()
    assert pm["active"] is False and pm["needed"] == 100
    assert client.get(f"{API}/trends/..%2Fx", headers=headers()).status_code in (400, 404)


def test_merge_split_add_and_delete(client, processed, session_video):
    sid, prog = processed
    _, dur = session_video
    ids = [d["id"] for d in prog["deliveries"]]
    r = client.post(f"{API}/sessions/{sid}/deliveries/merge", json={"delivery_ids": ids}, headers=headers())
    assert r.status_code == 200, r.text
    assert client.delete(f"{API}/sessions/{sid}", headers=headers()).status_code == 409  # busy while re-analysing
    p = _wait(client, sid)
    assert len(p["deliveries"]) == 1 and p["deliveries"][0]["end_s"] == pytest.approx(2 * dur, abs=0.01)
    kid = p["deliveries"][0]["id"]
    r = client.post(f"{API}/sessions/{sid}/deliveries/{kid}/split", json={"at_s": dur}, headers=headers())
    assert r.status_code == 200, r.text
    p = _wait(client, sid)
    assert [d["number"] for d in p["deliveries"]] == [1, 2] and all(d["status"] == "done" for d in p["deliveries"])
    bad = client.post(f"{API}/sessions/{sid}/deliveries/{kid}/split", json={"at_s": 0.1}, headers=headers())
    assert bad.status_code == 400
    r = client.post(f"{API}/sessions/{sid}/deliveries", json={"release_s": 0.9}, headers=headers())
    assert r.status_code == 201
    p = _wait(client, sid)
    assert len(p["deliveries"]) == 3
    gone = p["deliveries"][-1]
    assert client.delete(f"{API}/sessions/{sid}/deliveries/{gone['id']}", headers=headers()).status_code == 200
    p = client.get(f"{API}/sessions/{sid}/progress", headers=headers()).json()
    assert len(p["deliveries"]) == 2 and [d["number"] for d in p["deliveries"]] == [1, 2]
    if gone["analysis_id"]:
        assert client.get(f"{API}/analysis/{gone['analysis_id']}", headers=headers()).status_code == 404


def test_session_crud_and_delete(client):
    s = client.post(f"{API}/sessions", json={"type": "match"}, headers=headers()).json()
    assert s["type"] == "match" and s["deliveries"] == 0 and s["status"] == "empty"
    p = client.patch(f"{API}/sessions/{s['id']}", json={"notes": "windy", "date": "2026-11-01"}, headers=headers()).json()
    assert p["notes"] == "windy" and p["date"] == "2026-11-01"
    assert client.post(f"{API}/sessions", json={"type": "gym"}, headers=headers()).status_code == 422
    with open(SAMPLE, "rb") as f:
        bad = client.post(f"{API}/sessions/{s['id']}/upload", files={"video": ("x.avi", f, "video/x-msvideo")},
                          headers=headers())
    assert bad.status_code == 415
    assert client.delete(f"{API}/sessions/{s['id']}", headers=headers()).status_code == 200
    assert client.get(f"{API}/sessions/{s['id']}", headers=headers()).status_code == 404


def test_v2_database_migrates_to_sessions(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    SQLModel.metadata.create_all(eng, tables=[db.Job.__table__, db.Analysis.__table__, db.Feedback.__table__])
    with eng.begin() as c:
        c.exec_driver_sql("PRAGMA user_version=2")
    db._migrate(eng)
    with eng.connect() as c:
        tables = {r[0] for r in c.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"profile", "training_session", "delivery", "analysis", "job", "training_plan", "share_link"} <= tables
        assert c.exec_driver_sql("PRAGMA user_version").scalar() == db.SCHEMA_VERSION == 4


def test_calibration_endpoints(client, processed):
    lm = client.get(f"{API}/calibration/landmarks", headers=headers()).json()
    assert "bowl_stumps_middle_top" in lm["landmarks"] and len(lm["landmarks"]["bowl_stumps_middle_top"]) == 3
    aid = _current_analysis(client, processed[0])
    r = client.put(f"{API}/analysis/{aid}/calibration", json={"method": "pitch", "side": {"points": {}}}, headers=headers())
    assert r.status_code == 400 and r.json()["code"] == "NO_SECOND_CLIP"  # a single-clip delivery
    assert client.get(f"{API}/analysis/{aid}/calibration", headers=headers()).status_code == 404


def _current_analysis(client, sid):
    """A delivery's analysis id as it is now (merge/split in an earlier test re-analyse under new ids)."""
    ds = client.get(f"{API}/sessions/{sid}/progress", headers=headers()).json()["deliveries"]
    return next(d["analysis_id"] for d in ds if d["analysis_id"])


def test_body3d_files_are_served(client, processed):
    aid = _current_analysis(client, processed[0])
    g = client.get(f"{API}/analysis/{aid}/body3d.glb", headers=headers())
    if g.status_code == 404:
        pytest.skip("no 3D body (PyTorch not installed)")
    assert g.status_code == 200 and g.content[:4] == b"glTF" and g.headers["content-type"] == "model/gltf-binary"
    j = client.get(f"{API}/analysis/{aid}/body3d.json", headers=headers()).json()
    assert j["source"] in ("lifted", "smplx", "measured") and len(j["positions"]) == j["frames"]
    assert set(j["events"]) == {"bfc", "ffc", "release"} and len(j["com"]) == j["frames"]
