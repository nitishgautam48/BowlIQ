# BowlIQ: Windows commands (project at `E:\bowliq`)

Unzip `BowlIQ.zip` into `E:\` first, so you have `E:\bowliq\backend` and `E:\bowliq\frontend`.
Use **PowerShell**. Every block is meant to be run in order.

> **Already installed an earlier version?** Skip to "Updating an existing install" at the end. Your analyses, `.env`,
> `.venv`, `node_modules` and downloaded models are kept.

## 0. One-time installs (any PowerShell window)

```powershell
winget install Gyan.FFmpeg
winget install Python.Python.3.11
winget install OpenJS.NodeJS.LTS
```

Close PowerShell and open a new one, then check:

```powershell
ffmpeg -version
py -3.11 --version
node --version
```

## 1. Backend setup (once)

```powershell
E:
cd E:\bowliq\backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell refuses to run `Activate.ps1`, run this once, then the activate line again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

```powershell
python -m pip install --upgrade pip
pip install --require-hashes -r requirements-dev.win.lock
copy .env.example .env
notepad .env
```

(In `.env` you can paste a free Gemini key into `GEMINI_API_KEY=`. Leaving it empty is fine.)

Run the test suite (57 tests, about 1 minute; the first run also downloads the pose model):

```powershell
python -m pytest -q
```

## 2. Start the backend (every time; Terminal 1)

```powershell
E:
cd E:\bowliq\backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-server-header
```

The first start prints **your access token**. To see it again later:

```powershell
type E:\bowliq\backend\storage\.api_token
```

Health check (should show `"ok":true`):

```powershell
curl.exe http://127.0.0.1:8000/api/v1/health
```

## 3. Frontend setup (once; Terminal 2)

```powershell
E:
cd E:\bowliq\frontend
copy .env.example .env.local
npm ci
npm test
npm run build
```

## 4. Start the frontend (every time; Terminal 2)

```powershell
E:
cd E:\bowliq\frontend
npm start
```

Open http://localhost:3000 → sign in with the access token → **Analyze a sample clip** or **Start an analysis**.

## GPU (RTX 4060): optional, for faster analysis

Update the NVIDIA driver first (GeForce Experience / NVIDIA App, or nvidia.com). Then, with the backend venv active:

```powershell
cd E:\bowliq\backend
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

If pip says no matching version, use the CUDA 12.8 build instead:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

```powershell
pip install -r requirements-gpu.txt
pip install --force-reinstall --no-deps opencv-contrib-python==5.1.0.95
```

(The last line restores the OpenCV build MediaPipe needs, because Ultralytics pulls in a second OpenCV package.)

Check the GPU is visible to PyTorch (should print `True NVIDIA GeForce RTX 4060…`):

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Restart the backend. The console should say `Pose engine: ultralytics_yolo26x_pose on gpu; video encoder: h264_nvenc`,
and Settings → Backend status shows the same. To go back to the CPU engine, set `BOWLIQ_POSE_BACKEND=mediapipe` in
`.env`.

### Perception upgrade (v4.0): RTMPose + MotionBERT on the RTX 4060

RTMDet and RTMPose run on ONNX Runtime; MotionBERT (3D) runs on PyTorch. Use the **CUDA 12.8** PyTorch build: it
ships the CUDA 12 libraries that `onnxruntime-gpu` 1.23 uses.

```powershell
cd E:\bowliq\backend
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

```powershell
pip install -r requirements-rtm.txt
```

Check that both use the GPU. The first command should print `True`:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

The second loads the RTMDet model on the GPU (downloading it once) and should print a list starting with
`CUDAExecutionProvider`. If it prints only `CPUExecutionProvider`, the CUDA libraries didn't load:

```powershell
python -c "from app.pipeline import rtm; print(rtm.session('rtmdet_m_person').get_providers())"
```

(`onnxruntime.preload_dlls()` on its own prints "Failed to load cublas…" lines when the CUDA libraries come with
PyTorch rather than separate NVIDIA pip packages. That's harmless: BowlIQ imports PyTorch first, which loads them.)

MotionBERT (3D angles) is now used automatically. To also try the RTMPose engine, add `BOWLIQ_POSE_BACKEND=rtm` to
`backend\.env`. It isn't the default yet: on the 14 labelled clips it beat MediaPipe from behind the bowler but lost
elsewhere. Restart the backend. The first analysis downloads the models once (about 230 MB for RTMPose, 170 MB for MotionBERT, checked by SHA-256); the
console then says `Pose engine: rtmpose_m_halpe26 on gpu`. Each report's Coach view → Diagnostics → context.json shows the
time per stage (`stages[].seconds`) and `timings.pose_ms_per_frame`.

* No NVIDIA GPU: `pip install onnxruntime==1.23.2 torch` instead (CPU; slower but works).
* Back to MediaPipe only: set `BOWLIQ_POSE_BACKEND=mediapipe` in `.env`.

## Sessions (v5.0): one long video, every delivery

The web app doesn't have a sessions screen yet; use the API (it's all local). With the backend running, in
PowerShell, first set your token (from `backend\storage\.api_token`, or your `BOWLIQ_API_TOKENS` entry):

```powershell
$h = @{ Authorization = "Bearer $(Get-Content E:\bowliq\backend\storage\.api_token)" }
```

Set your profile once:

```powershell
Invoke-RestMethod -Method Put -Uri http://localhost:8000/api/v1/profile -Headers $h -ContentType "application/json" -Body '{"name":"Me","height_cm":180,"bowling_arm":"right","bowling_type":"fast","level":"club","goal":"more pace"}'
```

Create a session and upload a video (up to 10 minutes). `curl.exe` is built into Windows:

```powershell
$s = Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/sessions -Headers $h -ContentType "application/json" -Body '{"type":"nets"}'
```

```powershell
curl.exe -H "Authorization: Bearer $(Get-Content E:\bowliq\backend\storage\.api_token)" -F "video=@E:\videos\nets_session.mp4" "http://localhost:8000/api/v1/sessions/$($s.id)/upload"
```

Watch the progress (run it again until `status` is `ready`):

```powershell
(Invoke-RestMethod -Uri "http://localhost:8000/api/v1/sessions/$($s.id)/progress" -Headers $h).deliveries | Format-Table number, status, progress, stage, release_s
```

Session summary, workload and a trend:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/sessions/$($s.id)/summary" -Headers $h | ConvertTo-Json -Depth 6
```

```powershell
Invoke-RestMethod -Uri http://localhost:8000/api/v1/workload -Headers $h | ConvertTo-Json -Depth 4
```

```powershell
Invoke-RestMethod -Uri http://localhost:8000/api/v1/trends/stride_length_pct_height -Headers $h | ConvertTo-Json -Depth 4
```

The interactive API docs at http://localhost:8000/api/v1/docs list every session endpoint and let you try them.

Optional, for the XGBoost + SHAP stage of the pace model:

```powershell
pip install -r requirements-analytics.txt
```

## 3D body (v6.0): GVHMR + SMPL-X (optional, for the full body model)

Without this, BowlIQ shows its skeleton-based 3D body (nothing to install). For GVHMR's SMPL-X body:

1. Register and download the models yourself: SMPL-X at https://smpl-x.is.tue.mpg.de (SMPL-X v1.1, NPZ) and SMPL at
   https://smpl.is.tue.mpg.de (SMPL for Python v1.1.0).
2. Install Miniconda (https://docs.anaconda.com/miniconda/), then in an **Anaconda Prompt**, one command at a time:

```powershell
cd E:\
```
```powershell
git clone https://github.com/zju3dv/GVHMR
```
```powershell
cd E:\GVHMR
```
```powershell
conda create -y -n gvhmr python=3.10
```
```powershell
conda activate gvhmr
```
```powershell
pip install -r requirements.txt
```
```powershell
pip install -e .
```

3. Put the files in place. GVHMR's checkpoints come from the Google Drive link in `E:\GVHMR\docs\INSTALL.md`:

```powershell
mkdir E:\GVHMR\inputs\checkpoints\body_models\smplx, E:\GVHMR\inputs\checkpoints\body_models\smpl, E:\bowliq\backend\models\body_models\smplx -Force
```
```powershell
copy $env:USERPROFILE\Downloads\SMPLX_NEUTRAL.npz E:\GVHMR\inputs\checkpoints\body_models\smplx\
```
```powershell
copy $env:USERPROFILE\Downloads\SMPLX_NEUTRAL.npz E:\bowliq\backend\models\body_models\smplx\
```
```powershell
copy $env:USERPROFILE\Downloads\basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl E:\GVHMR\inputs\checkpoints\body_models\smpl\SMPL_NEUTRAL.pkl
```

4. Tell BowlIQ where GVHMR is: edit `E:\bowliq\backend\config\pipeline.yaml` → `body3d:` →
   `repo_dir: "E:/GVHMR"` and `python: "C:/Users/<you>/miniconda3/envs/gvhmr/python.exe"`. Restart the backend.
   The next analysis says "3D body model (GVHMR, SMPL-X)" in the 3D view; if a file is missing, the analysis
   warnings name it with its exact path.

5. Check the 3D angles against 2D on the side-on test clips:

```powershell
cd E:\bowliq\backend
```
```powershell
.\.venv\Scripts\python scripts\validate_body3d.py
```

### Two-camera Measured 3D (optional)

```powershell
pip install -r requirements-twocam.txt
```
```powershell
pip install --no-deps pose2sim==0.10.50
```

Then upload a delivery with both clips, calibrate it (pitch markings via `PUT /api/v1/analysis/<id>/calibration`,
or `python scripts\calibrate_checkerboard.py --help` for the checkerboard method) and recompute it.

## Optional

Separate worker process (instead of the one built into the API): set `BOWLIQ_EMBEDDED_WORKER=false` in `.env`, restart
the backend, then in a third window:

```powershell
E:
cd E:\bowliq\backend
.\.venv\Scripts\Activate.ps1
python -m app.worker
```

Backup (safe while running) and restore (stop the backend first):

```powershell
python scripts\backup.py backup E:\BowlIQBackups
```

```powershell
python scripts\backup.py restore E:\BowlIQBackups\bowliq-20261121-093000
```

Analyse a whole folder and check accuracy against Kinovea measurements:

```powershell
python scripts\run_folder.py E:\clips --bowler "Alex" --height 175
```

```powershell
python scripts\validate.py E:\clips\manual.csv --runs E:\clips\bowliq_runs.csv
```

Code checks:

```powershell
ruff check app scripts tests
```

```powershell
bandit -q -r app -s B404,B603
```

```powershell
pip-audit -r requirements.txt
```

After updating from an older version, make old analyses seek smoothly on the Compare page (one time):

```powershell
python scripts\reencode_videos.py
```

Regenerate the synthetic sample clip:

```powershell
python scripts\make_sample.py
```

## Troubleshooting

* `ffmpeg` not found → reopen PowerShell after `winget install Gyan.FFmpeg`.
* `pip install --require-hashes` fails → make sure you're on Python 3.11 (`python --version` inside the venv). As a
  fallback: `pip install -r requirements-dev.txt` (same versions, without hash checking).
* Sign-in says the token is wrong → copy it again from `storage\.api_token` (no spaces).
* "Backend offline" banner → Terminal 1 must be running.
* Port in use → `netstat -ano | findstr :8000`, then close that program, or start with `--port 8001` and set
  `NEXT_PUBLIC_API_URL=http://localhost:8001` in `frontend\.env.local` (then `npm run build` again).

## SAM 3.1 bowler tracking (optional, needs the RTX 4060)

SAM 3.1 runs in its own Python 3.12 environment (BowlIQ's backend stays as it is). One-time set-up in a new
PowerShell window (Miniconda: `winget install Anaconda.Miniconda3`, then reopen PowerShell):

```powershell
conda create -n sam3 python=3.12 -y
```

```powershell
conda activate sam3
```

```powershell
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

```powershell
cd E:\; git clone https://github.com/facebookresearch/sam3.git; cd E:\sam3; pip install -e .
```

Accept the licence on https://huggingface.co/facebook/sam3.1 (signed in), create a read token at
https://huggingface.co/settings/tokens, then log in (it asks for the token; it's stored on your PC, not in BowlIQ):

```powershell
hf auth login
```

Find this environment's Python (copy the path it prints):

```powershell
python -c "import sys; print(sys.executable)"
```

Open BowlIQ's pipeline settings:

```powershell
notepad E:\bowliq\backend\config\pipeline.yaml
```

Under `tracking:` → `sam:`, set `mode: "auto"` and `python:` to the path you copied (keep the quotes), save. Then
compare it with the regular tracker on the labelled clips (first run downloads the weights, ~3.5 GB):

```powershell
cd E:\bowliq\backend; .\.venv\Scripts\Activate.ps1; python scripts\regression.py --sam --jobs 1
```

"OK: no clip failed or got worse" means it's safe to keep on. Each row shows `SAM <n> fr` when SAM chose the bowler.
If SAM 3.1 won't install on Windows (its official support is Linux), keep `mode: "off"`: nothing else changes.

## Updating to v7.0 (sessions app, training plan, share, Ask)

Stop both terminals first (Ctrl+C). Unzip over the project (your `.env`, `storage`, `models` and `.venv` are kept):

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\BowlIQ.zip" -DestinationPath E:\ -Force
```

Backend: no new Python packages. The database migrates itself to schema v4 on start. Run the tests:

```powershell
cd E:\bowliq\backend; .\.venv\Scripts\Activate.ps1; python -m pytest -q -m "not slow"
```

Expect `268 passed, 9 deselected` (about 10 minutes on the CPU).

Frontend: one new package (`@mediapipe/tasks-vision`, the in-browser pose check for Record):

```powershell
cd E:\bowliq\frontend; npm ci; npm run build
```

Start both as usual (Terminal 1 `uvicorn app.main:app`, Terminal 2 `npm start`), then open http://localhost:3000.
Signed in, it goes straight to **Home**; a first visit shows the four welcome steps.

**Record on your phone.** Browsers allow the camera only on `https://` or `localhost`. To use Record from a phone,
serve BowlIQ over HTTPS (for example the Caddy set-up in `deploy/`), or film with the camera app and use **Upload**
(this also gets the phone's 120/240 fps slow motion, which the browser can't record).

**Ask your analysis** uses your Gemini key. The free tier is enough. Add it to `backend\.env` if you haven't already:

```powershell
notepad E:\bowliq\backend\.env
```

Put `GEMINI_API_KEY=` followed by your key on its own line, save, and restart the backend.

**Use Groq for Ask (recommended: fast, generous free tier).** Create a key at https://console.groq.com/keys, then open
your settings file:

```powershell
notepad E:\bowliq\backend\.env
```

Add this line with your key and save (keep `GEMINI_API_KEY` too if you like: it becomes the backup):

```
GROQ_API_KEY=your_groq_key_here
```

Restart the backend, then check it:

```powershell
cd E:\bowliq\backend; .\.venv\Scripts\Activate.ps1; python -m app.cli.llm_check
```

**If Ask says the assistant is unavailable**, check your Gemini set-up. This lists the models your key can use and sends
one tiny test request (your key is never printed):

```powershell
cd E:\bowliq\backend; .\.venv\Scripts\Activate.ps1; python -m app.cli.gemini_check
```

**Install as an app:** in Chrome or Edge, open BowlIQ and choose *Install BowlIQ* from the address bar.

## Updating an existing install (v4.0)

Stop both terminals first (Ctrl+C). Then, in a new PowerShell window:

```powershell
Expand-Archive -Path "$env:USERPROFILE\Downloads\BowlIQ.zip" -DestinationPath E:\ -Force
```

```powershell
E:
cd E:\bowliq\backend
.\.venv\Scripts\Activate.ps1
python -m pytest -q -m "not slow"
```

Expect `227 passed, 9 deselected`. The slow invariance tests run the real pose model on augmented copies of the sample clip
(about 2–4 minutes):

```powershell
python -m pytest -q -m slow
```

Then the regression suite over the 14 labelled clips in `tests\clips` (the first run caches the skeletons, about
5–10 minutes on CPU; later runs take seconds per clip):

```powershell
$env:POSE_BACKEND="mediapipe"; python scripts\regression.py --jobs 2
```

It should end with `OK: no clip failed or got worse.` Label a new clip with:

```powershell
python scripts\label_clip.py tests\clips\my_clip.mp4
```

Rebuild the frontend:

```powershell
cd E:\bowliq\frontend
npm install
npm run build
```

Start the backend (Terminal 1):

```powershell
E:
cd E:\bowliq\backend
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-server-header
```

Start the frontend (Terminal 2):

```powershell
E:
cd E:\bowliq\frontend
npm start
```

Open http://localhost:3000/new.

* Every report now says what it detected about the clip (camera view, bowling arm, direction, which person is the
  bowler, each key moment) with a confidence. If anything is uncertain, a **"Check detection"** banner appears and
  the panel under the video opens: fix the dropdowns, step to a frame and press **Set as BFC / FFC / Release**, or
  pick the bowler from the thumbnails, then **Recompute**. The report, video and PDF are redone in a few seconds,
  without re-uploading.
* Switch to **Coach** view and open **Diagnostics** to see the signals graph (ankle speeds, wrist height, hip speed
  and each detection method's guess) and the key frames.
* All analysis thresholds are in `backend\config\pipeline.yaml` (commented). If you change one, re-run
  `python scripts\regression.py`: accept the change only if it still says OK.
* Analyses made before v3.0 can't use Recompute (no cached skeleton); "Correct them" still works for those.

### Optional: Gemini video check (v3.2)

Gemini watches each clip first and points out the bowler, camera view, bowling arm and slow motion; the
measurements are still made on your PC. The clip is sent to Google. First measure whether it helps on your 14
labelled clips. Copy your clips into `E:\bowliq\backend\tests\clips` under the names in the `.json` files, make sure
`GEMINI_API_KEY` is set in `backend\.env`, then run the two checks below.

Normal run:

```powershell
cd E:\bowliq\backend
.\.venv\Scripts\Activate.ps1
$env:POSE_BACKEND="mediapipe"; python scripts\regression.py --jobs 2
```

With Gemini:

```powershell
$env:POSE_BACKEND="mediapipe"; python scripts\regression.py --jobs 2 --gemini
```

If the Gemini run shows more `PASS` rows (and no `FAIL`), switch it on: open `backend\.env`, set
`BOWLIQ_GEMINI_VIDEO=1`, save, and restart the backend.
