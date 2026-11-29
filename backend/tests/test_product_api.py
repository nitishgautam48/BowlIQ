"""Product APIs behind the session-centred UX: filmstrip review before analysis, multi-clip upload, summary extras
(per-ball, evidence, previous-session comparison), dashboard, training plans, annotations and comments, share links,
the session PDF and Ask (with a stubbed model)."""
import shutil
import subprocess
import time

import pytest
from fastapi.testclient import TestClient

from app.ask import answer as A
from app.main import app
from app.sessions import segment
from tests.apiclient import API, OTHER, SAMPLE, ensure_sample, headers

FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _wait(client, sid, until=("ready",), timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = client.get(f"{API}/sessions/{sid}/progress", headers=headers()).json()
        if p["status"] in until and (p["job"] is None or p["job"]["status"] in ("done", "failed")):
            return p
        time.sleep(0.5)
    raise AssertionError(f"session stuck: {p}")


def _clips(client, sid, n, review):
    ensure_sample()
    files = [("clips", (f"c{i}.mp4", open(SAMPLE, "rb"), "video/mp4")) for i in range(n)]  # noqa: SIM115
    try:
        return client.post(f"{API}/sessions/{sid}/clips", files=files, data={"review": "1" if review else "0"},
                           headers=headers())
    finally:
        for _, (_, f, _) in files:
            f.close()


@pytest.fixture(scope="module")
def two_sessions(client):
    """An older session (1 clip, analysed straight away) and a newer one (2 clips, reviewed then analysed)."""
    old = client.post(f"{API}/sessions", json={"date": "2026-10-01"}, headers=headers()).json()["id"]
    r = _clips(client, old, 1, review=False)
    assert r.status_code == 200 and r.json()["job_id"], r.text
    _wait(client, old)
    new = client.post(f"{API}/sessions", json={"date": "2026-10-08"}, headers=headers()).json()["id"]
    r = _clips(client, new, 2, review=True)
    assert r.status_code == 200 and r.json()["job_id"] is None and len(r.json()["delivery_ids"]) == 2
    return old, new


def test_clips_wait_for_review_then_analyse(client, two_sessions):
    _old, new = two_sessions
    p = client.get(f"{API}/sessions/{new}/progress", headers=headers()).json()
    assert p["status"] == "review" and [d["status"] for d in p["deliveries"]] == ["detected", "detected"]
    assert all(d["clip"] for d in p["deliveries"])
    # filmstrip thumbnails through a signed session link (what an <img> uses)
    q = client.get(f"{API}/sessions/{new}/links", headers=headers()).json()["query"]
    did = p["deliveries"][0]["id"]
    img = client.get(f"{API}/sessions/{new}/deliveries/{did}/thumb.jpg?f=0.5&{q}")
    assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"
    assert client.get(f"{API}/sessions/{new}/deliveries/{did}/thumb.jpg?f=0.5").status_code == 401
    src = client.get(f"{API}/sessions/{new}/deliveries/{did}/source?{q}", headers={"Range": "bytes=0-99"})
    assert src.status_code == 206
    # trim in review: no analysis starts
    r = client.patch(f"{API}/sessions/{new}/deliveries/{did}", json={"start_s": 0.0, "end_s": 1.2}, headers=headers())
    assert r.status_code == 200 and r.json()["job_id"] is None
    assert client.patch(f"{API}/sessions/{new}/deliveries/{did}", json={"start_s": 0.0, "end_s": 0.3},
                        headers=headers()).status_code == 400
    # merging two separate clips is refused
    ids = [d["id"] for d in p["deliveries"]]
    assert client.post(f"{API}/sessions/{new}/deliveries/merge", json={"delivery_ids": ids}, headers=headers()).status_code == 400
    r = client.post(f"{API}/sessions/{new}/analyse", headers=headers())
    assert r.status_code == 200 and r.json()["deliveries"] == 2
    done = _wait(client, new)
    assert all(d["status"] == "done" for d in done["deliveries"])


def test_review_mode_for_a_long_video(client, monkeypatch, tmp_path):
    ensure_sample()
    lst = tmp_path / "l.txt"
    lst.write_text(f"file '{SAMPLE}'\nfile '{SAMPLE}'\n")
    video = tmp_path / "s.mp4"
    subprocess.run([FFMPEG, "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(video)], check=True)
    monkeypatch.setattr(segment, "segment_video", lambda src, work, duration, progress=None: [
        segment.Found(0.9, 0.0, 1.2, 0.0, 1.25, "High", "test", 0), segment.Found(2.1, 1.25, 2.5, 1.25, 2.5, "High", "test", 0)])
    sid = client.post(f"{API}/sessions", json={}, headers=headers()).json()["id"]
    with open(video, "rb") as f:
        r = client.post(f"{API}/sessions/{sid}/upload", files={"video": ("s.mp4", f, "video/mp4")}, data={"review": "1"},
                        headers=headers())
    assert r.status_code == 200
    p = _wait(client, sid, until=("review",))
    assert [d["status"] for d in p["deliveries"]] == ["detected", "detected"] and not p["deliveries"][0]["analysis_id"]
    r = client.post(f"{API}/sessions/{sid}/deliveries/merge", json={"delivery_ids": [d["id"] for d in p["deliveries"]]},
                    headers=headers())
    assert r.status_code == 200 and r.json()["job_id"] is None  # still reviewing: nothing analysed yet
    p = client.get(f"{API}/sessions/{sid}/progress", headers=headers()).json()
    assert len(p["deliveries"]) == 1 and p["deliveries"][0]["status"] == "detected"
    assert client.delete(f"{API}/sessions/{sid}", headers=headers()).status_code == 200


def test_summary_extras_and_previous_session(client, two_sessions):
    old, new = two_sessions
    s = client.get(f"{API}/sessions/{new}/summary", headers=headers()).json()
    assert s["ready"] and len(s["per_ball"]) == 2
    b = s["per_ball"][0]
    assert {"delivery", "number", "analysis_id", "ball_speed_kmh", "metrics", "outside"} <= set(b)
    assert all("frame" in m and "status" in m for m in b["metrics"].values())
    assert s["vs_previous"] and s["vs_previous"]["session_id"] == old and isinstance(s["vs_previous"]["changes"], list)
    for f in s["fixes"]:
        assert "best_ball" in f and "worst_ball" in f
    again = client.get(f"{API}/sessions/{new}/summary", headers=headers()).json()  # cached
    assert again["per_ball"] == s["per_ball"]
    assert client.get(f"{API}/sessions/{old}/summary", headers=headers()).json()["vs_previous"] is None


def test_dashboard(client, two_sessions):
    _old, new = two_sessions
    d = client.get(f"{API}/dashboard", headers=headers()).json()
    assert d["latest_session"]["id"] == new and d["sessions"] >= 2
    assert len(d["trends"]["points"]) >= 2 and "this_week" in d["workload"]
    assert {"profile", "onboarded", "focus", "plan"} <= set(d)
    assert client.get(f"{API}/dashboard", headers=headers(OTHER)).json()["latest_session"] is None


def test_training_plan(client, two_sessions, monkeypatch):
    from app.api import sessions_routes as SR
    from app.api import training_routes as TR
    _old, new = two_sessions
    real = SR.cached_summary
    fixes = [{"metric": "front_knee_flexion_ffc_to_release", "title": "Front knee bends after landing", "unit": "°",
              "measured": 18.0, "target_text": "< 10°"},
             {"metric": "stride_length_pct_height", "title": "Over-long delivery stride", "unit": "% height",
              "measured": 88.0, "target_text": "75–85 % height"}]
    monkeypatch.setattr(SR, "cached_summary", lambda sid, owner: {**real(sid, owner), "fixes": fixes} if sid == new else real(sid, owner))
    p = client.post(f"{API}/plans", json={"session_id": new, "start_date": "2026-10-09"}, headers=headers()).json()
    assert len(p["days"]) == 14 and p["days"][13]["kind"] == "retest" and p["days"][3]["kind"] == "rest"
    drills = [i for d in p["days"] for i in d["items"] if i["kind"] == "drill"]
    from app.report.generator import coaching_notes  # drills are verbatim coaching notes
    allowed = {x for k in ("front_knee_flexion_ffc_to_release", "stride_length_pct_height") for x in coaching_notes()[k]["drill"]}
    assert drills and all(i["text"] in allowed for i in drills)
    assert TR.PLAN_DAYS == 14
    item = p["days"][0]["items"][0]["id"]
    r = client.patch(f"{API}/plans/{p['id']}/items", json={"item_id": item, "done": True}, headers=headers()).json()
    assert r["progress"]["done"] == 1
    cur = client.get(f"{API}/plans/current", headers=headers()).json()
    assert cur["id"] == p["id"] and cur["days"][0]["items"][0]["done"]
    assert client.get(f"{API}/dashboard", headers=headers()).json()["plan"]["id"] == p["id"]
    assert client.patch(f"{API}/plans/{p['id']}/items", json={"item_id": "nope", "done": True}, headers=headers()).status_code == 404
    assert client.delete(f"{API}/plans/{p['id']}", headers=headers()).status_code == 200
    assert client.get(f"{API}/plans/current", headers=headers()).json() is None


def test_retest_compares_the_next_session(two_sessions, monkeypatch):
    import json

    from app.api import sessions_routes as SR
    from app.api import training_routes as TR
    from app.models.db import TrainingPlan
    old, new = two_sessions
    monkeypatch.setattr(SR, "cached_summary", lambda sid, owner: {"ready": True, "metrics": {
        "front_knee_flexion_ffc_to_release": {"median": 9.0, "unit": "°", "name": "Front knee flexion"}}})
    plan = TrainingPlan(id="p1", owner_id="tester", source_session_id=old, start_date="2026-10-02",
                        fixes_json=json.dumps([{"metric": "front_knee_flexion_ffc_to_release", "title": "Front knee",
                                                "unit": "°", "baseline": 18.0}]), days_json="[]")
    rt = TR.retest(plan, "tester")
    assert rt["session_id"] == new and rt["changes"][0]["better"] is True and rt["improved"] == 1


def test_annotations_and_comments(client, two_sessions):
    _old, new = two_sessions
    aid = client.get(f"{API}/sessions/{new}/progress", headers=headers()).json()["deliveries"][0]["analysis_id"]
    items = [{"id": "a1", "frame": 10, "kind": "angle", "points": [[0.1, 0.2], [0.3, 0.4], [1.5, -1]], "color": "#F87171"},
             {"id": "a2", "frame": 12, "kind": "text", "points": [[0.5, 0.5]], "text": "Brace here"}]
    r = client.put(f"{API}/analysis/{aid}/annotations", json={"items": items}, headers=headers()).json()
    assert r["items"][0]["points"][2] == [1.0, 0.0]  # clamped into the frame
    assert client.get(f"{API}/analysis/{aid}/annotations", headers=headers()).json()["items"][1]["text"] == "Brace here"
    assert client.put(f"{API}/analysis/{aid}/annotations", json={"items": [{**items[0], "kind": "blob"}]},
                      headers=headers()).status_code == 422
    c = client.post(f"{API}/analysis/{aid}/comments", json={"frame": 20, "text": "Look at the front knee"}, headers=headers()).json()
    assert c["frame"] == 20 and client.get(f"{API}/analysis/{aid}/comments", headers=headers()).json()["items"][0]["id"] == c["id"]
    assert client.get(f"{API}/analysis/{aid}/comments", headers=headers(OTHER)).status_code == 404
    assert client.delete(f"{API}/analysis/{aid}/comments/{c['id']}", headers=headers()).status_code == 200


def test_share_links_are_read_only_and_scoped(client, two_sessions):
    old, new = two_sessions
    s = client.post(f"{API}/share", json={"kind": "session", "id": new}, headers=headers()).json()
    assert s["path"] == f"/share/{s['token']}"
    assert client.post(f"{API}/share", json={"kind": "session", "id": new}, headers=headers()).json()["token"] == s["token"]
    pub = client.get(f"{API}/public/share/{s['token']}").json()  # no sign-in
    assert pub["kind"] == "session" and pub["summary"]["ready"] and len(pub["deliveries"]) == 2
    aid, q = next(iter(pub["media"].items()))
    assert client.get(f"{API}/analysis/{aid}/video?clean=true&{q}", headers={"Range": "bytes=0-99"}).status_code == 206
    other_aid = client.get(f"{API}/sessions/{old}/progress", headers=headers()).json()["deliveries"][0]["analysis_id"]
    assert client.get(f"{API}/analysis/{other_aid}/video?{q}").status_code == 401  # the signature is for that ball only
    d = client.post(f"{API}/share", json={"kind": "delivery", "id": aid}, headers=headers()).json()
    pd = client.get(f"{API}/public/share/{d['token']}").json()
    assert pd["kind"] == "delivery" and pd["result"]["id"] == aid and "feedback" not in pd["result"]
    assert client.post(f"{API}/share", json={"kind": "delivery", "id": aid}, headers=headers(OTHER)).status_code == 404
    assert client.delete(f"{API}/share/{d['token']}", headers=headers()).status_code == 200
    assert client.get(f"{API}/public/share/{d['token']}").status_code == 404


def test_session_pdf(client, two_sessions):
    _old, new = two_sessions
    r = client.get(f"{API}/sessions/{new}/pdf", headers=headers())
    assert r.status_code == 200 and r.content[:4] == b"%PDF" and "attachment" in r.headers["content-disposition"]
    q = client.get(f"{API}/sessions/{new}/links", headers=headers()).json()["query"]
    assert client.get(f"{API}/sessions/{new}/pdf?{q}").status_code == 200


# ───────────────────────────── Ask ─────────────────────────────

def test_ask_retrieves_and_cites(client, two_sessions, monkeypatch):
    _old, new = two_sessions
    seen = {}

    def fake(question, docs, history, feedback):
        seen["docs"] = docs
        sess = next(d for d in docs if d["id"] == f"session:{new}")
        return A.AskOut(answer=f"Your last session had {sess['balls_analysed']} balls analysed.",
                        citations=[f"session:{new}", "made-up-id"], no_data=False)
    from app.ask.retrieval import build_context
    q = "How many balls in my last session?"
    out = A.answer(q, build_context("tester", q), [], call=fake)
    assert out["available"] and out["citations"] == [{"id": f"session:{new}", "label": "Session 2026-10-08 (nets)"}]
    assert any(d["id"] == f"session:{new}" for d in seen["docs"])


def test_ask_rejects_invented_numbers_and_says_no_data():
    docs = [{"id": "session:s1", "label": "Session 2026-10-08", "median_ball_speed_kmh": 121.4}]
    calls = []

    def inventing(question, d, history, feedback):
        calls.append(feedback)
        return A.AskOut(answer="You bowled 135 km/h.", citations=["session:s1"], no_data=False)
    out = A.answer("speed?", docs, [], call=inventing)
    assert len(calls) == 2 and "135" in calls[1] and out["no_data"] and "won't guess" in out["answer"]

    def honest(question, d, history, feedback):
        return A.AskOut(answer="Median speed was 121.4 km/h.", citations=["session:s1"], no_data=False)
    assert A.answer("speed?", docs, [], call=honest)["answer"] == "Median speed was 121.4 km/h."

    def none(question, d, history, feedback):
        return A.AskOut(answer="whatever", citations=[], no_data=True)
    assert A.answer("my VO2 max?", docs, [], call=none)["answer"] == A.NO_DATA

    def uncited(question, d, history, feedback):
        return A.AskOut(answer="Median speed was 121.4 km/h.", citations=[], no_data=False)
    assert A.answer("speed?", docs, [], call=uncited)["no_data"]


def test_ask_endpoint_without_a_key(client, two_sessions):
    r = client.post(f"{API}/ask", json={"question": "How is my front knee?"}, headers=headers()).json()
    assert r["available"] is False and "GEMINI_API_KEY" in r["answer"] and r["documents"] >= 1


def test_session_clip_matches_single_clip_analysis(client, two_sessions):
    """A clip analysed inside a session must give exactly what the same clip gives as a single upload (the session
    path once re-encoded a cut copy, which moved key moments and lost slow-motion/VFR timing)."""
    from tests.apiclient import poll, upload
    old, _new = two_sessions
    p = client.get(f"{API}/sessions/{old}/progress", headers=headers()).json()
    aid = p["deliveries"][0]["analysis_id"]
    s = client.get(f"{API}/analysis/{aid}", headers=headers()).json()
    prof = client.get(f"{API}/profile", headers=headers()).json()  # the session path uses the profile's height/arm
    extra = {k: v for k, v in (("bowler_height_cm", prof.get("height_cm")), ("bowling_arm", prof.get("bowling_arm"))) if v}
    job = upload(client, bowler_name="Me", **extra).json()["job_id"]
    d = poll(client, job)["result"]
    assert {k: v["frame"] for k, v in s["events"].items()} == {k: v["frame"] for k, v in d["events"].items()}
    assert s["video"]["frame_count"] == d["video"]["frame_count"] and s["video"]["fps"] == d["video"]["fps"]
    assert {m["key"]: m["value"] for m in s["metrics"]} == {m["key"]: m["value"] for m in d["metrics"]}


def test_reanalyse_all_balls(client, two_sessions):
    old, _new = two_sessions
    r = client.post(f"{API}/sessions/{old}/analyse?all=true", headers=headers())
    assert r.status_code == 200 and r.json()["deliveries"] == 1
    p = _wait(client, old)
    assert p["status"] == "ready" and all(d["status"] == "done" for d in p["deliveries"])


def test_overlay_angles_match_the_metrics(client, two_sessions):
    """The live overlay draws the analysis's own front leg and labels it with the measured angle, so at the key moments
    it shows exactly the reported metric (it once guessed the leg from the bowling arm and re-measured from pixels)."""
    old, _new = two_sessions
    aid = client.get(f"{API}/sessions/{old}/progress", headers=headers()).json()["deliveries"][0]["analysis_id"]
    r = client.get(f"{API}/analysis/{aid}", headers=headers()).json()
    kp = client.get(f"{API}/analysis/{aid}/keypoints", headers=headers()).json()
    assert kp["front_leg"] in ("left", "right") and len(kp["angles"]["front_knee"]) == len(kp["frames"])
    m = {x["key"]: x for x in r["metrics"]}
    knee = m["front_knee_angle_ffc"]
    if knee["value"] is not None:
        assert abs(kp["angles"]["front_knee"][r["events"]["ffc"]["frame"]] - knee["value"]) < 0.1
    trunk = m["trunk_forward_flexion_release"]
    if trunk["value"] is not None:
        assert abs(abs(kp["angles"]["trunk"][r["events"]["release"]["frame"]]) - abs(trunk["value"])) < 0.1
