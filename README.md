# BowlIQ — AI fast-bowling biomechanics analyzer

Upload a side-on clip of one delivery (plus an optional front-on clip). BowlIQ tracks the skeleton on every frame,
finds back foot contact (BFC), front foot contact (FFC) and release, measures the delivery with plain geometry, judges
it against published research or your personal baseline, and writes a ranked, calm coaching report with an annotated
video and a PDF.

* **AI does perception only** (MediaPipe pose). **Measurement is NumPy geometry.** The LLM (Gemini Flash, optional)
  only explains the numbers it is given, and its output is rejected if it invents a number.
* Every metric carries `value, unit, view, frame, confidence (High/Medium/Low), confidence_reason, status`.
  If something can't be measured reliably, it is `not_measured` with a reason, never a guess.
* 100 % free and local: no paid APIs, no Redis, no cloud. SQLite with a lease-based job queue, token sign-in,
  per-user data isolation, rate limits and signed media links (see CHANGES.md for the security hardening).

```
bowliq/
├── backend/            FastAPI + pipeline (Python 3.11)
│   ├── app/            main.py, api/, core/ (config, jobs, storage), models/ (schemas, db),
│   │                   pipeline/ (one module per stage), biomech/, analysis/, report/
│   ├── models/         pose_landmarker_heavy.task (downloaded automatically on first run)
│   ├── samples/        sample_delivery.mp4 (synthetic, see "Sample clip")
│   ├── scripts/        run_folder.py, validate.py, make_sample.py
│   ├── storage/        SQLite DB + per-analysis files (gitignored)
│   └── tests/          pytest suite
└── frontend/           Next.js 16 + React 19 + TypeScript (types/analysis.ts = API contract)
```

---

## 1. Windows 11 setup (project in `E:\bowliq`)

Unzip `BowlIQ.zip` into `E:\` so the folders are `E:\bowliq\backend` and `E:\bowliq\frontend`.
See **WINDOWS_COMMANDS.md** for the copy-paste command list; the short version:

```powershell
winget install Gyan.FFmpeg
winget install Python.Python.3.11
winget install OpenJS.NodeJS.LTS
```

Open a **new** PowerShell window (so PATH updates), then:

```powershell
E:
cd E:\bowliq\backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --require-hashes -r requirements-dev.win.lock
copy .env.example .env
python -m pytest -q
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-server-header
```

If `Activate.ps1` is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (once), then activate again.

* **First start** downloads the pinned pose model (`pose_landmarker_heavy.task`, ~30 MB) into `backend\models\` and
  verifies its SHA-256. It then **prints your access token** in the console and saves it in
  `backend\storage\.api_token` (`type storage\.api_token` shows it).
* **Sign in:** open http://localhost:3000 → you are sent to the sign-in page → paste the token.
* **Several people:** set `BOWLIQ_API_TOKENS=name1:longtoken1,name2:longtoken2` in `.env`; each person only sees
  their own deliveries.
* **Lock files:** `requirements*.win.lock` / `*.linux.lock` pin every package with SHA-256 hashes (verified to install
  on Windows/Python 3.11). `requirements.txt` holds the same top-level pins without hashes.

Frontend (second PowerShell window):

```powershell
cd E:\bowliq\frontend
copy .env.example .env.local
npm ci
npm test
npm run build
npm start
```

(`npm run dev` instead of `build` + `start` for live reloading while editing.)

### `.env` reference

| Key | Default | Meaning |
|---|---|---|
| `BOWLIQ_API_TOKENS` | empty | `owner:token` pairs (tokens ≥ 16 chars). Empty = one auto-generated token |
| `GEMINI_API_KEY` | empty | Optional free key (https://aistudio.google.com/apikey). Empty = template report |
| `GROQ_API_KEY` | empty | Groq key for Ask and the report text (tried first when set; your question and stored numbers are sent to Groq) |
| `GROQ_MODEL` | `auto` | `auto` picks from the models your key can use; or pin one |
| `BOWLIQ_LLM_PROVIDER` | `auto` | `auto` = Groq then Gemini; `groq` / `gemini` = only that one |
| `GEMINI_MODEL` | `auto` | `auto` picks the newest stable Flash model your key can use (so Google retiring a model doesn't break anything); or pin a name from Google AI Studio. A retired pinned name falls back to `auto` |
| `BOWLIQ_CORS_ORIGINS` | `http://localhost:3000,…` | Frontend origins allowed to call the API |
| `BOWLIQ_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Host names the API answers to (DNS-rebinding protection) |
| `BOWLIQ_MAX_QUEUED_JOBS` | 5 | Per-user cap on waiting/running analyses |
| `BOWLIQ_RATE_ANALYZE_PER_MIN` / `_READ_PER_MIN` | 6 / 600 | Per-user rate limits |
| `BOWLIQ_RETENTION_DAYS` | 0 | Auto-delete analyses older than N days (0 = keep) |
| `BOWLIQ_EMBEDDED_WORKER` | true | false = run `python -m app.worker` as a separate process |
| `BOWLIQ_STORAGE_DIR` | `backend\storage` | Database + analysis files location |
| `BOWLIQ_POSE_BACKEND` | auto | auto (as in v3; see `perception.auto_primary`) / rtm (RTMDet + ByteTrack + RTMPose) / yolo / mediapipe / vitpose (placeholder) |
| `BOWLIQ_YOLO_IMGSZ` / `BOWLIQ_YOLO_BATCH` | 1280 / 8 | GPU engine input size and batch |
| `BOWLIQ_VIDEO_ENCODER` | auto | auto / nvenc / x264 |
| `BOWLIQ_POSE_DELEGATE` | auto | MediaPipe delegate: auto / cpu / gpu (GPU delegate isn't available on Windows) |

## 1b. Using an NVIDIA GPU (RTX 4060 etc.)

Two optional GPU accelerations; the app works the same without them.

| Stage | CPU (default) | GPU |
|---|---|---|
| Pose (largest share of the time) | MediaPipe Pose Landmarker heavy | Ultralytics **YOLO26x-pose** on CUDA, batched, FP16 |
| Video encoding (preprocess + 2 renders) | libx264 | **NVENC** (`h264_nvenc`) |

* **NVENC** needs nothing extra: the Gyan ffmpeg build includes it. At startup BowlIQ runs a 0.2 s trial encode and
  uses NVENC if it works, otherwise libx264 (`BOWLIQ_VIDEO_ENCODER=auto|nvenc|x264`).
* **GPU pose engine**: install PyTorch with CUDA and `requirements-gpu.txt` (commands in WINDOWS_COMMANDS.md → GPU).
  With `BOWLIQ_POSE_BACKEND=auto` (default) it's used whenever a CUDA GPU is available. The weights
  (`yolo26x-pose.pt`, 126 MB) download once from the official Ultralytics GitHub release and are SHA-256 verified.
  If it can't find the bowler in a clip (it ignores the cartoon sample, for example), MediaPipe is used for that clip
  automatically and the report says so.
* **Accuracy check**: on a real 58 fps phone delivery both engines gave the same events as frame-by-frame manual
  review (BFC 69/70, FFC 76/76, release 84/85; manual ≈ 67–70, 76, 84–85) and the same bowling arm. Joint angles differ
  by a few degrees between the engines (e.g. front knee at FFC 151° vs 161°), so don't mix engines within one
  bowler's baseline if you can avoid it.
* **Speed**: not measured on an RTX 4060 (no GPU in the build environment). YOLO26x-pose is ~1 s/frame on a laptop
  CPU, versus roughly 20–40 ms/frame expected on a 4060 in FP16 at 1280 px. `BOWLIQ_YOLO_IMGSZ=960` trades a little
  detail for about twice the speed. `/api/v1/health` (and Settings) shows which engine, device and encoder are active.
* Licence: Ultralytics is AGPL-3.0, which is fine for personal, non-commercial use.

## 2. Running, tests, backups, Docker

* Backend: `uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-server-header` (API docs at
  http://localhost:8000/api/v1/docs).
* Optional separate worker: set `BOWLIQ_EMBEDDED_WORKER=false` and run `python -m app.worker` in another window. Jobs
  are claimed atomically from SQLite with a lease, so any number of workers is safe.
* Tests: `python -m pytest -q` (57 backend tests) and `npm test` (frontend). Lint: `ruff check app scripts tests`,
  `bandit -q -r app -s B404,B603`, `pip-audit -r requirements.txt`.
* Backup (safe while running): `python scripts\backup.py backup E:\BowlIQBackups` (keeps 14 by default).
  Restore (server stopped): `python scripts\backup.py restore E:\BowlIQBackups\bowliq-YYYYMMDD-HHMMSS`.
* Docker / self-hosting: `docker compose up --build` (API, worker and web, non-root, read-only root filesystems,
  bound to 127.0.0.1). For internet exposure put `deploy/Caddyfile` (TLS, body-size limit, HSTS) in front and set
  `BOWLIQ_ALLOWED_HOSTS` / `BOWLIQ_CORS_ORIGINS` to your domains.
* CI: `.github/workflows/ci.yml` runs lint, bandit, pip-audit, pytest, tsc, frontend tests, npm audit and the build.

## 3. Filming guide

Side-on, square to the popping crease, about **10 m** away, camera at **hip height** on a **tripod**, **60 fps
minimum (120+ preferred)**, landscape, whole body in view from the last 3–4 run-up strides to follow-through.
Optional front-on clip from behind the stumps, recorded at the same time: **clap once, loudly, after both phones start recording**, about equally far from both phones, so the clips are synced automatically. If other people are in view, tap the bowler (and shade bystanders) in the upload's "Who is the bowler?" step. Under 50 fps the clip is accepted with Low quality and a warning.

## 4. Pipeline

| Stage | Module | What it does |
|---|---|---|
| Quality | `pipeline/quality.py` | fps, resolution, duration, rotation; camera motion (frame difference outside the person box); side/front view from run-up geometry. Hard-fails only unreadable files or < 1 s (and > 30 s after trim). |
| Preprocess | `pipeline/preprocess.py` | trim, auto-rotate, long side ≤ 1280, constant frame rate with each frame at its true time (variable-frame-rate phone clips are converted at their nominal rate, e.g. 59.94, repeating a frame only where the phone skipped one), H.264 temp MP4. |
| Sync (two clips) | `pipeline/sync.py` | front_time = side_time + offset. Sound first: GCC-PHAT and onset cross-correlation must agree within 4 ms and still agree with the matched sound blanked out; else the release moment in both clips (±1–2 frames); else not synced (align by hand in Linked playback). |
| Pose | `pipeline/pose.py` | MediaPipe Tasks PoseLandmarker (heavy), VIDEO mode with timestamps, every frame; 33 → 17 COCO joints + heel and toe of each foot (21). Bowler selection (`pipeline/tracking.py`): the person you tapped, else the top-3 candidates by steady horizontal travel tried in turn; people inside ignore zones are dropped; frame-to-frame tracking uses predicted position, body size and a torso/leg colour signature so it can't jump to a different-looking person. |
| Smooth | `pipeline/smooth.py` | frame-level left/right label swaps of knee+ankle and elbow+wrist undone by constant-velocity continuity (MediaPipe often swaps legs side-on); gaps (visibility < 0.5) ≤ 6 frames interpolated, longer gaps left missing; Savitzky–Golay (~30 ms window, odd, ≥ 5; lighter on the bowling arm); bowling arm = the wrist that rises furthest above the nose anywhere in the clip (2nd-highest frame, so one bad frame can't decide; whole clip because release isn't always in the 2nd half); direction detected and mirrored so the maths always runs left→right. |
| Events | `pipeline/events.py` | FFC: after the last airborne phase, first frame where the front ankle's horizontal speed drops > 60 % vs its approach speed (peak over the previous 0.1 s, ≥ 3 frames; the original "previous 3 frames" rule missed gradual real-world stops) and its vertical speed is ≈ 0 (allowing 60 ms for heel-to-flat settling). Both bowling-arm hypotheses are tried; the one whose wrist is highest above its own shoulder at release wins. "Hand above the head" falls back to eyes/ears/shoulders when the face is hidden. BFC: same on the back ankle before FFC. Release: highest bowling wrist within 150 ms after FFC. Plausibility gates (a run-up; hand clearly above the head at release; BFC < FFC < release). Otherwise `EVENTS_NOT_FOUND` with a filming fix. |
| Adapting to imperfect video | `pipeline/adapt.py` | camera-movement correction (background tracked, people masked, kept only if the planted foot gets stiller), enlarged-quarters search and zoomed second pass for small/dark bowlers, refusal under 70 px tall. `BOWLIQ_ADAPT_VIDEO=false` turns it off. |
| Camera angle | `pipeline/quality.py` | side-on / front-on / behind / diagonal from the run-up (sideways travel, growth or shrink of a posture-robust body length, shoulder width). Main clip: side-on or diagonal; second clip: front-on or behind (diagonal at Low). Clips uploaded the wrong way round are swapped. |
| 3D rotation | `pipeline/three_d.py` | with the clips synced and the second clip front-on/behind: shoulder and hip lines in the horizontal plane from both views (side-on → along the pitch, second → across it), second phone interpolated to the exact synced time, its turn from the line of the run measured from the run-up and undone. Replaces the flattened hip–shoulder separation and counter-rotation. |
| Multi-delivery verdicts | `analysis/consistency.py` | consistent / occasional / one-off issues across the last 5–20 deliveries (Medium/High confidence only), drills for repeated issues, personal trends. |
| Combining clips | `pipeline/orchestrator.py` | with a sound sync the side-on key moments are carried into the second clip; when the second clip's own detection agrees, both go up one confidence level. |
| Real-footage checks | `pipeline/metrics.py` | **Oblique camera:** if the planted back foot (BFC) and front foot (FFC) aren't on one image line (> 10° tilt) the run isn't square to the camera, so stride and run-up speed drop to Low confidence (> 20°: not measured) and ball speed isn't reported. **Planted front foot:** if the tracked front ankle moves > 12 % of body height between FFC and release, the leg estimate is unreliable (blur/occlusion), so front-knee-at-release, knee flexion and release height are not measured. |
| Scale | `pipeline/scale.py` | body height px = average of (nose → mean ankle in the most upright frame × 1.07) and (shank + thigh + trunk + neck→nose segment lengths × 1.07, posture-robust). Their disagreement is the scale uncertainty, which caps confidence of distance/speed metrics and widens the ball-speed ±. With your height: metres per pixel; without: body-relative units. |
| Metrics | `pipeline/metrics.py`, `biomech/angles.py` | see below. |
| Ball speed | `pipeline/ball_speed.py` | needs your height. MOG2 background subtraction + ball-sized round/streaked blob filter + nearest-to-predicted-path association for up to 20 frames after release; straight-line fit; `± ` from fit residual and pixel quantisation (×1.5 under 50 fps). Not reported when unscaled, the camera moves, or fewer than 4 ball positions are found. |
| Baseline | `analysis/baseline.py` | ≥ 10 deliveries: mean (and SD) of the top 25 % by ball speed, or the most recent 10 when speed isn't available. |
| Rules | `analysis/rules.py`, `analysis/benchmarks.yaml` | severity = normalised deviation × weight × confidence factor (High 1.0 / Medium 0.7 / Low 0.4); top 3 findings (never padded), up to 3 strengths, kinetic chain, injury flags. |
| Report | `report/generator.py`, `report/coaching_notes.md` | Gemini Flash gets only the findings JSON and the allowed cues/drills; structured JSON output; every number must appear in the input (rounding tolerance) and cues/drills must be verbatim from the notes, else the deterministic template is used. API errors and 429s also fall back. |
| Video | `report/render_video.py` | skeleton, knee and trunk angle arcs with labels, BFC/FFC/RELEASE labels, frame counter, 4× repeated frames (0.25× slow motion) for release ± 0.3 s; H.264 yuv420p faststart. A matching overlay-free video is served for the interactive player. |
| PDF | `report/pdf.py` | headline, ball speed, top fixes with sources, load patterns, key frames (BFC/FFC/release), metrics table, sources, limits. |

### Generalisation (v3.0): no per-clip tuning

* **One config file.** Every threshold lives in `backend/config/pipeline.yaml`, in seconds, body heights or fractions
  of the clip's own signal (units in the comments). Override the path with `BOWLIQ_PIPELINE_CONFIG`.
* **Clip context** (`pipeline/clip_context.py`): rotation (verified with the pose), direction, bowling arm, view and
  bowler, each with a confidence and the reasons, shown in the report under "Check detection".
* **Key moments by consensus** (`pipeline/consensus.py`): 3 methods for release and FFC and 2 for BFC. On
  disagreement the result is Low confidence with `needs_review` and the reason.
* **Stages degrade, they don't fail.** A job fails only for an unreadable video, no person, or a clip under 1 s.
  `result.stages` says which steps ran.
* **Corrections:** `POST /api/v1/analysis/{id}/recompute` reuses the cached keypoints (`cache.pkl`) and takes seconds.
  Corrections are logged in `storage/corrections.jsonl`.
* **Diagnostics:** `storage/debug/{id}/` (signals.png, context.json, key frames, roles.mp4, pose3d.json), shown in Coach view, with a rotatable 3D skeleton synced to the roles video.
* **Regression:** `backend/tests/clips/` (video + sidecar JSON). Run `python scripts/regression.py`; it must end with
  `OK` before any change to the pipeline or config is accepted. `scripts/label_clip.py` labels new clips.
  `tests/test_invariance.py` checks mirror, frame rate, scale, crop and rotation.

### Perception (v4.0): two pose models, limb identity, 3D

* **Detection + tracking:** RTMDet-m finds people in every frame and ByteTrack keeps their identities; the bowler is
  the track with the run-up pattern (sustained travel, sharp deceleration, big arm swing), never the biggest person.
* **2D pose:** with `BOWLIQ_POSE_BACKEND=rtm`, RTMPose-m Halpe-26 (top-down, with heels and toes) is the primary
  estimator and MediaPipe runs on the bowler's crop as the secondary. It isn't the default yet: on the 14 labelled
  clips it scored 5 pass / 3 flagged / 5 fail vs MediaPipe's 8 / 6 / 0. Per frame and joint their disagreement (body heights) lowers that joint's
  confidence, and joints the primary misses are filled from the secondary. Models: OpenMMLab's official ONNX
  exports, run with ONNX Runtime (CUDA on an NVIDIA GPU). `BOWLIQ_POSE_BACKEND=auto|rtm|yolo|mediapipe|vitpose`
  (vitpose is a placeholder for later).
* **Identity** (`pipeline/identity.py`):
  * Left/right leg and arm swaps are undone per frame with a Hungarian assignment against motion-predicted limbs,
    with hysteresis so labels can't flicker.
  * Limbs then get roles: the front leg is the foot that lands at FFC, the back leg the one landing at BFC, and the
    bowling arm comes from the clip context.
  * Every metric uses roles, never raw labels.
  * Corrections are logged in the diagnostics and drawn in `roles.mp4`.
* **3D lifting:** MotionBERT (Human3.6M) lifts the corrected 2D sequence. Knee angles, trunk flexion, lateral
  flexion, hip–shoulder separation and shoulder counter-rotation are computed in 3D.
* **View-aware gating:**
  * A 2D angle is used only if the limb's plane is within 20° of the picture; otherwise the 3D value is used.
  * Confidence is High only when 3D and a valid 2D agree within 7°, Medium with one source, Low when they disagree.
  * Per metric, `angles.source` in `config/pipeline.yaml` is `auto` (the rule above), `2d`, `3d` or `off` (ignore
    3D). Knees ship as `off`: on the side-on regression clips MotionBERT's knees were 12–42° more bent than the
    reliable side-on 2D, while trunk flexion agreed within 4°.
  * `config/pipeline.yaml → angles` holds these limits and the per-metric source.
* **Foot contacts:** heel and toe keypoints add two methods to the BFC/FFC consensus: the foot's lowest point
  settling, and heel-strike speed collapse.
* **Validation:** `python scripts/validate.py your_kinovea.csv --sources --clips-dir tests/clips` prints the mean
  absolute error per metric for MediaPipe-2D, RTMPose-2D and 3D-lifted. `--write-config` keeps the most accurate
  source per metric.
* **Install:** `pip install -r requirements-rtm.txt` (ONNX Runtime GPU) plus PyTorch (for MotionBERT). Without them,
  BowlIQ runs as before with MediaPipe and 2D angles.

### Sessions (v5.0): one long video, every delivery, session analytics

**Data model.**
* A **profile** per account: name, height, bowling arm, bowling type, level and goal. Session analyses use it.
* **Sessions**: date, type (nets / match), notes.
* **Deliveries**: each one is an ordinary analysis, so `/analysis/{id}/…` (video, keypoints, 3D, metrics, events,
  ball speed, PDF, recompute) works on it unchanged.

**Automatic delivery segmentation** (`app/sessions/segment.py`). `POST /api/v1/sessions/{id}/upload` takes one
video of up to 10 minutes (≤ 4 GB).
1. A pose pass runs over a light copy of the video (15 fps, 720 px) for everyone in view.
2. People are linked into tracks, and track pieces broken by motion blur are stitched back together.
3. A **run-up** is sustained travel of more than 1.2 body heights per second for at least 0.6 s. Travel combines
   motion across the picture with the change in body size, so it works from side-on, front-on or behind.
4. The **release** is about 0.35 s after the **gather**: arms up, a wrist above the head for at least 2 of 3
   frames, near the end of the run-up. Run-ups without a gather (walking back, a fielder) are ignored.
5. The **follow-through** ends when travel drops back under 0.5 BH/s.
6. Each delivery is cut from the original video, from release − 2.5 s to release + 1.5 s. That covers 1.5 s before
   BFC → 1 s after release, plus the segmentation's timing error. It is then analysed with the full single-clip
   pipeline, and progress is reported per delivery.
* **Measured:** on five real side-on deliveries joined into one video, all 5 were found, with release errors of
  0.02–0.13 s and no false detections (`tests/test_segment.py`, slow).
* **Editing:** you can merge, split, delete or add a delivery by hand (if one was missed, give its release time).
  Only the affected deliveries are re-analysed.

**Analytics modules** (`app/analytics/`, each with tests in `tests/test_analytics.py`). They read a compact
per-delivery trace (`trace.npz`: 2D keypoints, 3D pose, key moments, scale, leg roles), saved by every analysis.

| Module | What it computes |
|---|---|
| `kinematic_sequence.py` | Angular velocity of pelvis rotation, trunk flexion, shoulder-line rotation and the bowling arm. Peak times relative to FFC, peak order, and a sequencing score: share of segment pairs peaking proximal → distal, 0–100. The pelvis and shoulder rotations need 3D; without it only trunk and arm are timed, at Low confidence. |
| `com.py` | Centre of mass from de Leva (1996) segment masses. Forward and vertical COM velocity at BFC, FFC and release; braking ratio = share of forward COM speed lost between FFC and release. In m/s with a height, otherwise body heights/s. |
| `action_type.py` | Shoulder and hip alignment at BFC, hip–shoulder separation and shoulder counter-rotation → side-on (< 30°), semi-open, front-on (> 60°) or mixed (SCR or separation ≥ 30°), after Portus et al. (2004). From 3D; without it, the shoulder alignment is estimated from 2D foreshortening at Low confidence, and mixed actions can't be detected. |
| `phases.py` | Durations of the run-up (last 5 strides, from foot contacts), gather, delivery stride, front-foot contact and follow-through. |
| `consistency.py` | Per-metric mean, SD and CV; release-point scatter with a 95 % ellipse. Action repeatability: mean DTW distance between pelvis-relative joint trajectories (3D if every ball has it), normalised to body height and resampled to 50 Hz. Anomalies: > 2 SD from the other balls on ≥ 3 metrics. A 0–100 consistency score. |
| `fatigue.py` | Linear trend of every metric and ball speed against ball number. Flagged when p < 0.05 and the change from first to last ball is ≥ 0.5 SD. |
| `workload.py` | Balls per session, weekly totals, acute:chronic ratio (this week vs the 4-week mean; flagged > 1.5 or < 0.8) and the 4-week trend. |
| `pace_model.py` | Active from 100 deliveries with a speed across ≥ 3 sessions. Ridge regression with leave-one-session-out CV first, then XGBoost + SHAP (optional, `pip install -r requirements-analytics.txt`). Reports only relationships with the same sign in ≥ 90 % of the held-out sessions, ≥ 0.25 km/h per SD, and LOSO R² > 0. |

**Session summary** (`GET /sessions/{id}/summary`):
* median of every metric ± IQR;
* best ball (fastest, or fewest metrics off target);
* consistency, fatigue flags, kinematic-sequence summary, typical action type, phases and COM;
* the **top 3 fixes**, judged on the session medians with the usual rules, each with how many balls had it;
* strengths: on target in ≥ 75 % of balls.

**Endpoints** (all under `/api/v1`; every existing endpoint is unchanged):

| Method | Path | Purpose |
|---|---|---|
| GET / PUT | `/profile` | `{ name, height_cm, bowling_arm, bowling_type, level, goal }` |
| POST / GET | `/sessions` | create `{ date?, type: nets\|match, notes? }` / list (with delivery counts) |
| GET / PATCH / DELETE | `/sessions/{id}` | one session / edit date, type, notes / delete with its deliveries |
| POST | `/sessions/{id}/upload` | multipart `video` (MP4/MOV, ≤ 10 min) → `{ job_id }`: segmentation + every delivery analysed |
| GET | `/sessions/{id}/progress` | session status, job stage, and every delivery's status / progress / stage / span / error |
| GET | `/sessions/{id}/deliveries`, `/sessions/{id}/deliveries/{did}` | deliveries with analytics; one delivery with its full analysis result |
| POST | `/sessions/{id}/deliveries/merge` | `{ delivery_ids: [...] }` neighbouring deliveries → one (re-analysed) |
| POST | `/sessions/{id}/deliveries/{did}/split` | `{ at_s }` → two deliveries (re-analysed) |
| POST | `/sessions/{id}/deliveries` | `{ release_s }` add a missed delivery |
| DELETE | `/sessions/{id}/deliveries/{did}` | remove a delivery (and its analysis) |
| GET | `/sessions/{id}/summary` | the session summary above |
| GET | `/workload?weeks=12` | per-session balls, weekly totals, ACWR, 4-week trend, flags |
| GET | `/trends/{metric}?weeks=26` | every delivery's value, per-session median ± IQR, linear trend across sessions (`ball_speed` works too) |
| GET | `/pace-model` | the pace model (or why it isn't active yet) |

* The session video is kept (in `storage/sessions/{id}/`) so deliveries can be re-cut after an edit. Deleting the
  session removes it.
* **Speed:** segmentation runs MediaPipe on the CPU, about 1 s of compute per second of video on this test machine,
  then each delivery takes the usual single-clip time (RTMPose and MotionBERT on the RTX 4060). A 10-minute session
  with 30 balls is roughly 10 minutes of segmentation plus 30 × the per-clip time.

### 3D body (v6.0): reconstruction, Measured 3D and the viewer

**Reconstruction** (`backend/app/pipeline/body3d/`). One `Body3DEstimator` interface, chosen in
`config/pipeline.yaml → body3d.estimator`:
* **`gvhmr`**: GVHMR (SIGGRAPH Asia 2024), an SMPL-X body (pose and shape) per frame with a gravity-aligned global
  trajectory. It runs in its own Python environment as a subprocess, fed **BowlIQ's bowler bounding boxes and 2D
  keypoints**, so it can't lock onto another person.
* **`lifted`**: the 2D-anchored MotionBERT skeleton, rigged and dressed in a stylised body. Always available with
  PyTorch.
* **`auto`** (default): GVHMR when it's set up, otherwise lifted.

Every body then goes through the same post-processing:
* one constant shape per bowler (median betas);
* anatomical joint limits (knees and elbows are hinges);
* One-Euro smoothing on joint **rotations** (quaternions, zero-lag), never on positions;
* the planted foot locked from BFC to FFC (back) and from FFC to just after release (front), so no foot skating;
* the run turned along the pitch, with the front foot landing just behind the popping crease;
* scale from your height (profile or upload).

Exports per delivery (`/analysis/{id}/body3d.glb` and `/body3d.json`):
* **GLB**: an animated, skinned body over the analysed window. About 240 KB for the stylised body; an SMPL-X body is
  about 1.5 MB. Both are capped at 15 MB and pass the Khronos glTF validator with 0 errors.
* **JSON**: per-frame 3D joints, angle series, centre of mass and its velocity, events, foot contacts and scale.

**3D body: model files.** Register (free for research and non-commercial use) and save them exactly here:

| File | Where it goes | From |
|---|---|---|
| `SMPLX_NEUTRAL.npz` | `backend/models/body_models/smplx/SMPLX_NEUTRAL.npz` **and** `<GVHMR>/inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz` | https://smpl-x.is.tue.mpg.de → Download → SMPL-X v1.1 (NPZ+PKL) |
| `SMPL_NEUTRAL.pkl` | `<GVHMR>/inputs/checkpoints/body_models/smpl/SMPL_NEUTRAL.pkl` (optional: `backend/models/body_models/smpl/`) | https://smpl.is.tue.mpg.de → SMPL for Python v1.1.0 (rename `basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl`) |
| GVHMR checkpoints | `<GVHMR>/inputs/checkpoints/{gvhmr,hmr2,vitpose,yolo}/` | the Google Drive link in GVHMR's `docs/INSTALL.md` |

* If anything is missing, the analysis says exactly which file and where it goes, and keeps the skeleton-based body.
  The same message appears in the diagnostics.
* **Licence:** GVHMR's code and the SMPL/SMPL-X models are for education, research and non-profit use only. Check
  their licences before any commercial use. BowlIQ's own code is unaffected.

**Measured 3D (two cameras).** When a delivery has a side-on clip **and** a front-on or behind clip:
1. **Sync:** audio cross-correlation, then refinement to the millisecond with both clips' body motion.
2. **Calibrate**, in one of two ways:
   * **Pitch markings:** `PUT /analysis/{id}/calibration` with ≥ 6 clicked landmarks per view, including a stump
     top. `GET /calibration/landmarks` lists them.
   * **Checkerboard:** `scripts/calibrate_checkerboard.py` builds the calibration file; upload it with
     `method: provided`.
3. **Triangulate** with Pose2Sim's confidence-weighted DLT.
4. **Inverse kinematics** in OpenSim through Pose2Sim (optional: `requirements-twocam.txt`).

These results are labelled **"Measured 3D"**, with higher confidence: High on their own, and Medium rather than Low
when they disagree with 2D. Tested on synthetic cameras:
* calibration recovers each camera to within 25 cm;
* triangulation is accurate to within 3 cm and the knee angle to within 4°;
* OpenSim IK recovers the model's own knee flexion to within 6°.

No real calibrated two-camera clip was available to test end to end.

**Angles.**
* **With a body model** (GVHMR or Measured 3D), every angle metric comes from 3D by default
  (`body3d.angle_source: 3d`). The 2D value is kept and the agreement shown in `context.angle_sources`.
* **With the skeleton-based body**, the per-metric `angles.source` rules apply (knees from 2D; see v4.1).
* `scripts/validate_body3d.py` prints the 3D-vs-2D table on the side-on clips.

**Viewer** (results page → 3D body; React Three Fiber + drei, loaded only when opened):
* **Scene:** matte stylised body with a cool rim light, a regulation pitch with creases and stumps, soft contact
  shadows, and a dark studio background from the app theme.
* **Camera:** presets for Side, Front, Top and Behind bowler, with smooth transitions; orbit and zoom.
* **Timeline:** one timeline shared with the 2D video (the video is the clock, frame-exact), BFC / FFC / release
  markers, speed 0.1×–1×, frame step.
* **Overlays:** angle arcs with labels, bowling-wrist path, centre of mass with a velocity arrow, joint heat by
  angular speed, foot-contact rings.
* **Ghost:** your fastest other ball or the previous ball, as a translucent body aligned at release.
* **Fallbacks:** a loading skeleton while the GLB loads, and the stick figure where WebGL isn't available.

### SAM 3.1 bowler tracking (optional, v7.2)

In a busy net, the hardest part is following the right person. A fielder or the next bowler running past just as the
bowler plants into the delivery stride can pull the regular tracker (motion and appearance) onto the wrong person
for the most important frames. With `tracking.sam.mode: auto`, Meta's **SAM 3.1** decides who the bowler is instead:

* **How it works:**
  * SAM 3.1 runs once per clip with the text prompt `person`, so it tracks every person and outlines each one on
    every frame. It handles occlusion behind the batter, umpire or net.
  * The bowler is the outline that covers the chosen seed: your tap, or the best run-up candidate.
  * On each frame, the pose detection whose joints lie inside that outline becomes the bowler's skeleton.
* **What stays the same:** joints, angles and key moments still come from the pose engine. SAM only decides who.
* **Fallback:** any problem (not set up, no GPU, timeout, the bowler not found in SAM's output) falls back to the
  regular tracker, exactly as before. Check detection shows "Followed with SAM 3.1" when it chose the bowler.
* **Its own environment:** SAM 3.1 needs Python 3.12, PyTorch 2.7+ and an NVIDIA GPU with CUDA 12.6+, so it runs in
  its own environment through `app/pipeline/sam_runner.py`, the same pattern as GVHMR. Set
  `tracking.sam.python` to that environment's Python. The weights (`facebook/sam3.1` on Hugging Face) need the
  licence accepted and `hf auth login`, or set `tracking.sam.checkpoint`.
* **Checking it on your clips:** `python scripts/regression.py --sam --jobs 1` runs the labelled clips with SAM and
  compares them with the stored best (exit 1 if any clip gets worse).
* **What's been verified so far:**
  * The runner was checked against the official predictor API (start_session / add_prompt / propagate_in_video /
    close_session) with a stand-in package.
  * A test reproduces the "passer-by" case: the regular tracker follows the wrong person for 19 of 40 frames, SAM's
    outlines for 0.
  * SAM 3.1 itself hasn't run here (no GPU), so the real comparison is the `--sam` regression on your machine.

### The app (v7.0): sessions and the training loop

The app is built around sessions. **Home → Capture → session report → training plan → re-test** is the main loop.
The single-clip analysis is still at `/new`.

* **Onboarding (`/onboarding`):** four skippable steps.
  1. Profile: name, height, arm, type, level.
  2. Goal: pace, accuracy, consistency or injury-free.
  3. An animated filming guide.
  4. First session: record or upload.

  Everything is editable later in **Settings → Profile & goal**.
* **Home (`/home`):**
  * a greeting and your current focus fix (with its cue and drill from `coaching_notes.md`);
  * **Start session**;
  * the latest session card;
  * sparklines over the last 10 sessions (ball speed, the focus metric, consistency);
  * plan progress with today's checklist;
  * this week's workload (balls, 4-week average, acute:chronic ratio, spike flags).
* **Capture (`/capture`):**
  * **Record** uses the phone or laptop camera. A live pose check runs in the browser (MediaPipe Pose Landmarker lite,
    WebAssembly) and draws an outline. It checks the frame rate the camera reports, the whole body in view, and a
    side-on view (shoulder width compared with trunk length). A green **Ready** shows once all three have held for a
    second. Recording still works if the check can't load.
  * **Upload** takes one nets video (up to 10 minutes) or up to 20 clips, by drag-and-drop with a queue.
  * Both go in review mode.
  * The browser's pose model is served by the backend: `/api/v1/public/models/pose-lite.task`, downloaded once from
    Google's model store, checked by SHA-256 and cached in `backend/models/`. Its WebAssembly runtime is copied from
    the npm package to `frontend/public/mediapipe/` on `npm run build` / `npm run dev`.
* **Review filmstrip (`/sessions/{id}`):**
  * the detected deliveries appear with thumbnails;
  * you can preview, trim (start and end handles), split at the paused frame, merge neighbours, delete, or add a missed
    ball by its release time;
  * **Analyse** then runs each ball, with per-ball progress, and finished balls open straight away.
* **Session report:**
  * header: date, balls, median speed ± half IQR, consistency, action-type badge;
  * three **session story** cards: biggest fix, improved since last session, and fatigue or consistency;
  * a ball-by-ball strip;
  * charts: metric by ball with its target band and fatigue trend, release-point scatter with the 95 % ellipse,
    kinematic sequence curves with peaks, and phase timing;
  * the top fixes on session medians, each with its best and worst ball side by side;
  * a before/after table against the previous session.
* **Delivery view (`/results/{id}`):**
  * the 2D video and 3D body on one timeline, open by default;
  * key-number cards, each opening **How we measured this**;
  * annotation tools (line, angle with its value, circle, freehand, text), autosaved per delivery;
  * comments pinned to frames;
  * **Share** and an **Action card** (a 1080×1350 PNG drawn in the browser).
* **Training plan (`/plan`):**
  * built from a session's top three fixes;
  * 14 days, with drills taken verbatim from `coaching_notes.md` and a cue each bowling day;
  * rest on days 4, 7 and 11, and a re-test on day 14;
  * a daily checklist (saved optimistically);
  * the next session analysed after the re-test date becomes the automatic before/after.
* **Share:**
  * read-only links (`/share/{token}`) for a session or one delivery;
  * a link shows only what it names, with media signed for exactly those analyses, and you can turn it off at any
    time;
  * the session PDF is at `/sessions/{id}/pdf`.
* **Ask your analysis:** a side panel (`/` or the top-bar button).
  * It uses Gemini on the free tier with `GEMINI_API_KEY`.
  * It retrieves only your own stored data (profile, sessions, deliveries, trends) and the coaching notes.
  * Every answer cites its sources.
  * A validator rejects any number that isn't in the retrieved data (one retry, then a safe fallback), and it answers
    "I don't have data for that." when the data isn't there.
  * Without a key, the panel says how to add one.
* **Polish:**
  * skeleton loading states, empty states, toasts and optimistic updates;
  * keyboard shortcuts (`g h`, `g c`, `g s`, `g p`, `/`, `?`, and `s` / `m` on a delivery);
  * a mobile tab bar;
  * an installable PWA (manifest, icons, a service worker that caches only the app shell, never API data or media);
  * a WCAG AA pass (axe-core) at 390, 768 and 1440 px.

## 5. Metrics and sources

| Key | View | Definition | Rule (benchmarks.yaml) | Source |
|---|---|---|---|---|
| `stride_length_pct_height` | side | back ankle at BFC → front ankle at FFC, horizontal, ÷ body height × 100 | band 75–85; pace 0.6, injury 0.6 | Spratford et al., 2016, Int J Sports Sci & Coaching |
| `front_knee_angle_ffc` | side | hip–knee–ankle angle at FFC (180° = straight) | monitor | Portus et al. (context) |
| `front_knee_angle_release` | side | same, at release | higher is better vs baseline; pace 0.7 | Ramachandran et al., 2024 meta-analysis |
| `front_knee_flexion_ffc_to_release` | side | max bend after FFC relative to the FFC angle (+ = bending) | flag ≥ 10° (flexor); pace 1.0 | Portus et al.; Worthington, King & Ranson, 2013, J Appl Biomech |
| `trunk_forward_flexion_release` | side | mid-hip→mid-shoulder vs vertical at release (+ = towards batter) | higher is better vs baseline; pace 0.5 | Worthington et al., 2013 |
| `release_height_pct_height` | side | wrist height above the planted front ankle at release ÷ body height × 100 | monitor | — |
| `runup_speed` | side | mid-hip horizontal speed, line fit over 0.3 s before BFC (m/s with height, else % height/s) | higher is better vs baseline; pace 1.0 | Worthington et al., 2013; Ramachandran et al., 2024 |
| `hip_shoulder_separation_bfc` | front | angle between shoulder and hip lines in the image plane at BFC | flag ≥ 30°; max confidence Medium | Portus et al., 2004 |
| `shoulder_counter_rotation` | front | (max shoulder-line angle BFC→FFC) − (angle at BFC) | injury flag ≥ 30° (mixed action); injury 1.0; max confidence Medium | Portus et al., 2004; Alway et al. |
| `trunk_lateral_flexion_release` | front | mid-hip→mid-shoulder sideways angle from vertical at release | monitor | — |

Front-on metrics without a front clip are `not_measured` with reason "Add a front-on clip". "Higher is better"
metrics are `info` ("Personal baseline unlocks after 10 deliveries") until the baseline exists, then `outside` when
below baseline − 1 SD. Load-pattern flags read "Load pattern worth checking with a coach or physio" — never a diagnosis.

## 6. API reference (v1)

Base path `/api/v1`. All errors are JSON `{ "code", "message", "fix" }` (internal errors carry only an error id).
Every route except `/health` needs `Authorization: Bearer <token>`; state-changing requests also need
`X-BowlIQ-Client: web` and an allowed `Origin`. Media routes (`video`, `frame`, `pdf`) also accept the short-lived
signed query from `/links` because `<video>`/`<img>` can't send headers. Users only ever see their own data
(other ids return 404).

| Method | Path | Notes |
|---|---|---|
| GET | `/health` | public: ffmpeg, model (verified), database, pose device, Gemini key present; no paths |
| GET | `/me` | the signed-in owner |
| POST | `/analyze` | multipart: `side_video` (required), `front_video`, `bowler_name`, `bowler_height_cm` (120–230), `trim_start_s`, `trim_end_s`, `side_tap` / `front_tap` (`t,x,y`: seconds into the uploaded clip and 0–1 frame fractions), `side_ignore` / `front_ignore` (`x0,y0,x1,y1;…`, up to 8 zones), `slow_motion` (×1–×60; omitted = detect), `camera_view` (side-on / front-on / behind; omitted = detect), `bowling_arm` (right / left; omitted = detect). With two clips, both phones should hear one loud clap (they are synced from sound). MP4/MOV (signature-checked), ≤ 200 MB (enforced before reading the body), 1–30 s after trim, finite numbers only. Rate-limited, per-user queue cap → `{ job_id }` |
| GET | `/jobs/{job_id}` | `{ job_id, status, stage, progress, error?, result? }` |
| GET | `/analysis/{id}` | `AnalysisResult` (`frontend/types/analysis.ts` = `backend/app/models/schemas.py`) |
| GET | `/analysis/{id}/links` | `{ query, expires_at }` signed media query (6 h) |
| GET | `/analysis/{id}/video` | annotated H.264 MP4, HTTP range support, immutable caching; `?clean=true` overlay-free; `?view=front` the front-on clip (overlay-free) |
| GET | `/analysis/{id}/keypoints` | `{ fps, width, height, joints[21], frames }` normalised 0–1, smoothed (17 COCO joints + heel and toe of each foot). `?view=front` for the front-on clip |
| GET | `/jobs/{id}/video`, `/jobs/{id}/links` | the processed clip of a failed job (kept 24 h when the failure can be fixed by marking) |
| POST | `/jobs/{id}/mark` | `{ bfc, ffc, release, slow_motion? }` → finish a failed analysis with key moments marked by hand |
| POST | `/analysis/{id}/reanalyze` | `{ bfc, ffc, release }` frame numbers set by hand → new job re-analysed with exactly those key moments (same video, same bowler) |
| POST | `/analysis/{id}/recompute` | `{ view?, bowling_arm?, direction?, bowler_track_id?, bfc_frame?, ffc_frame?, release_frame?, height_cm?, clear? }` → recomputes this delivery in place from the cached keypoints (seconds); logged to `storage/corrections.jsonl` |
| GET | `/analysis/{id}/body3d.glb`, `/analysis/{id}/body3d.json` | the 3D body (animated skinned GLB) and its joints, angles, COM, events |
| PUT / GET / DELETE | `/analysis/{id}/calibration` | two-camera calibration (pitch markings or provided cameras) for Measured 3D |
| GET | `/calibration/landmarks` | pitch landmarks (world positions) for calibration |
| GET | `/analysis/{id}/debug/{name}` | diagnostics: `signals.png`, `context.json`, `bfc.jpg`, `ffc.jpg`, `release.jpg`, `roles.mp4`, `pose3d.json` |
| GET | `/analysis/{id}/person/{cid}` | thumbnail of candidate person `cid` (from `context.candidates`) for "Choose bowler" |
| GET | `/bowlers/{name}/summary?last=10` | consistent vs one-off issues across recent deliveries, strengths, trends, coach summary |
| PUT | `/analysis/{id}/sync` | `{ "offset_s": number \| null }`: save a hand-adjusted alignment of the two clips (front_time = side_time + offset), or null for the automatic one |
| GET | `/analysis/{id}/frame/{n}` | JPEG with overlay (`?joint=` highlights a joint), cached on disk |
| GET | `/analysis/{id}/pdf` | PDF report |
| DELETE | `/analysis/{id}` | removes files and DB rows (feedback cascades) |
| POST | `/analysis/{id}/feedback` | `{ finding_rank, helpful }`, one vote per finding (updates in place) |
| GET | `/deliveries?bowler=&limit=&offset=` | paginated list |
| GET | `/bowlers` | bowlers with counts |
| GET | `/bowlers/{name}/history?limit=` | `{ deliveries[{…, metrics: {key: {value, unit}}}], baseline_active, deliveries_until_baseline }` |
| GET | `/compare?a=&b=` | both results + diffs (better/worse by each metric's direction; unit mismatches flagged) |
| GET | `/benchmarks` | rules, methods and sources |
| GET | `/samples`, `/samples/{name}` | sample clips |
| GET | `/metrics` | Prometheus text: requests, job outcomes, stage time, queue depth |
| GET / PUT | `/profile` | bowler profile and goal (onboarding / Settings) |
| GET | `/dashboard` | home screen: focus fix (+ cue / drill), latest session, trends (last 10 sessions), workload, plan |
| POST | `/sessions/{id}/upload` | one session video; form `review=1` stops after finding deliveries (status `review`), `fps` for browser recordings (WebM is converted to constant-frame-rate MP4) |
| POST | `/sessions/{id}/clips` | 1–20 clips (≤ 30 s each), each one delivery; `review=1` waits for the filmstrip |
| POST | `/sessions/{id}/analyse` | analyse every delivery still detected / pending / failed |
| PATCH | `/sessions/{id}/deliveries/{did}` | `{ start_s, end_s }` trim |
| GET | `/sessions/{id}/links` | signed query for session media (thumbnails, source video, PDF) |
| GET | `/sessions/{id}/deliveries/{did}/thumb.jpg?f=`, `/source` | filmstrip thumbnail; the video a delivery is cut from (range support) |
| GET | `/sessions/{id}/summary` | session summary + `per_ball`, best/worst ball per fix, kinematic-sequence curves, `vs_previous` |
| GET | `/sessions/{id}/pdf` | session report PDF |
| POST / GET / PATCH / DELETE | `/plans`, `/plans/current`, `/plans/{id}/items`, `/plans/{id}` | 2-week training plan from a session's fixes; tick items; end the plan. `retest` = automatic before/after |
| GET / PUT | `/analysis/{id}/annotations` | drawings per frame (line, angle, circle, freehand, text; points 0–1) |
| GET / POST / DELETE | `/analysis/{id}/comments` | comments pinned to frames |
| POST / GET / DELETE | `/share`, `/share/{token}` | read-only share links for a session or delivery |
| GET | `/public/share/{token}` | public: the shared session or delivery with media links signed for it only |
| GET | `/public/models/pose-lite.task` | public: the browser pose model (pinned, SHA-256 checked) |
| POST | `/ask` | `{ question, history, page }` → `{ answer, citations, no_data, checked }`; 20 per minute |

Jobs live in SQLite and are claimed atomically by a worker (embedded thread or `python -m app.worker`) that renews a
lease while working. On startup, jobs left `processing` whose lease has expired are marked failed with code
`INTERRUPTED`; queued jobs are kept and processed. The schema is versioned (`PRAGMA user_version`) and migrated
automatically, with foreign keys and cascades enabled.

## 7. Sample clip

`backend/samples/sample_delivery.mp4` is a **synthetic** side-on clip drawn with OpenCV (`scripts/make_sample.py`): a
shaded figure 1.80 m tall at 200 px/m, 120 fps, ground-truth BFC 70 / FFC 92 / release 104, and a ball released at
~122 km/h. MediaPipe detects the figure, so it exercises the full real pipeline (the detected events match the
ground truth exactly; ball speed reads about 127 ± 9 km/h, stride 81 % vs 80.6 % true). It is **not** a real bowler,
so its technique numbers mean nothing.

To replace it with a real clip: put any `.mp4`/`.mov` in `backend/samples/` (the first file alphabetically is used)
and delete the synthetic one. Use footage you own or a Creative Commons clip (e.g. search Wikimedia Commons for
"fast bowling" videos with a CC BY / CC BY-SA licence, and keep the attribution in `backend/samples/ATTRIBUTION.txt`).
"Analyze a sample clip" sends height 180 cm (the synthetic figure's height) and saves under the reserved bowler
"Sample (synthetic)", which never enters your history or personal baseline. Edit `SAMPLE_HEIGHT_CM` in
`frontend/lib/useSample.ts` to match a real clip.

## 8. Validating accuracy (Kinovea + validate.py)

1. Analyse your clips in bulk: `python scripts/run_folder.py D:\clips --bowler "Alex" --height 175`
   (writes `D:\clips\bowliq_runs.csv` mapping clip → analysis id).
2. Open each clip in [Kinovea](https://www.kinovea.org/) (free). Step frame by frame to find BFC, FFC and release and
   note their frame numbers (Kinovea counts from 0 if you set the time format to "frame number"; BowlIQ frames are
   counted on the trimmed, constant-frame-rate clip, so analyse untrimmed files with run_folder.py). Use the angle tool
   on the hip–knee–ankle at FFC and release, and the line tool against vertical for the trunk.
3. Write a CSV:
   ```csv
   clip,metric,manual_value,event,manual_frame
   nets1.mp4,front_knee_angle_ffc,158,,
   nets1.mp4,trunk_forward_flexion_release,34,,
   nets1.mp4,,,FFC,57
   nets1.mp4,,,release,66
   ```
4. Run `python scripts/validate.py manual.csv --runs D:\clips\bowliq_runs.csv` → MAE per metric and mean / max frame
   error (and ms) per event.

## 9. Known limits

* **2D video.** One camera can't measure rotation towards or away from it. Front-on rotation metrics are image-plane
  projections of 3D rotations and are capped at Medium confidence. Side-on angles assume the camera is square to the
  crease.
* **Frame rate.** At 30 fps an event can be 33 ms off, release may fall between frames and ball speed is less precise.
  Use 120 fps or more.
* **Scale.** Body height is nose-to-ankle × 1.07 in the most upright frame; errors there scale every metre value and
  the ball speed. Without your height, stride and release height are % of body height and speeds are % height/s.
* **Camera angle.** Distances along the pitch are only reported when both foot contacts sit on one image line
  (square-on camera); a phone filming from behind the bowler's shoulder or at an angle will get angles but no stride,
  run-up speed or ball speed.
* **Heel-first landings.** The 17-point skeleton has no heel or toe points, so foot contact is found from the ankle.
  When the bowler lands heel-first, the CPU engine can mark front foot contact 2–3 frames (~50 ms at 60 fps) after
  heel strike (seen on a real clip: manual 252–253, MediaPipe 256, GPU engine 253). Stride is measured between the
  settled foot positions (footprints), so it is not affected by this.
* **Clip framing.** Only the stretch where the bowler is on screen is analysed (empty lead-in/out is ignored and the
  report says which seconds were used). Clips filmed from in front of or behind the bowler are rejected with
  `WRONG_CAMERA_ANGLE`: side-on is required for the main clip.
* **Pose model.** Loose clothing, low light, motion blur and left/right leg swaps in side-on views reduce joint
  confidence; low-visibility joints are interpolated only across ≤ 6 frames.
* **Ball tracking** needs a steady camera, a ball visible against the background and ≥ 4 positions; otherwise it is
  reported as not measured.
* **Targets** are population ranges from the cited research; your coach may set different ones. BowlIQ never diagnoses
  injuries.
