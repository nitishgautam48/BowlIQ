"use client";
/* Record with the device camera: a framing guide, a live pose check (MediaPipe Pose Landmarker lite, in the browser)
   for frame rate / whole body in view / side-on, a green "Ready" state, then MediaRecorder. The recording is uploaded
   as a session video; BowlIQ finds the deliveries. Nothing leaves the device until "Use this recording". */
import { useCallback, useEffect, useRef, useState } from "react";
import { Icon } from "@/components/Icons";
import { POSE_MODEL_URL } from "@/lib/product";

type Check = "ok" | "warn" | "bad" | "wait";
interface Checks { fps: Check; body: Check; side: Check; fpsValue: number | null; live: "loading" | "on" | "off" }
type Lm = { x: number; y: number; visibility?: number };
interface PoseLike { detectForVideo(v: HTMLVideoElement, t: number): { landmarks: Lm[][] }; close(): void }

const MIME = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"];
const EDGES: [number, number][] = [[11, 12], [11, 23], [12, 24], [23, 24], [11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28]];

function judge(lm: Lm[] | undefined): { body: Check; side: Check } {
  if (!lm) return { body: "bad", side: "wait" };
  const vis = (i: number) => (lm[i]?.visibility ?? 1) > 0.5;
  const inside = (i: number) => lm[i] && lm[i].x > 0.02 && lm[i].x < 0.98 && lm[i].y > 0.01 && lm[i].y < 0.99;
  const need = [0, 11, 12, 23, 24, 27, 28];
  const body: Check = need.every((i) => vis(i) && inside(i)) ? "ok" : need.filter((i) => vis(i)).length >= 4 ? "warn" : "bad";
  // side-on: the shoulder line looks short compared with the trunk (it points along the camera's line of sight)
  const sw = Math.hypot(lm[11].x - lm[12].x, lm[11].y - lm[12].y);
  const mid = (a: number, b: number) => ({ x: (lm[a].x + lm[b].x) / 2, y: (lm[a].y + lm[b].y) / 2 });
  const tl = Math.hypot(mid(11, 12).x - mid(23, 24).x, mid(11, 12).y - mid(23, 24).y);
  const ratio = tl > 0 ? sw / tl : 1;
  const side: Check = ratio < 0.35 ? "ok" : ratio < 0.6 ? "warn" : "bad";
  return { body, side };
}

export function Recorder({ onRecorded }: { onRecorded: (file: File, fps: number | null) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const stream = useRef<MediaStream | null>(null);
  const rec = useRef<MediaRecorder | null>(null);
  const chunks = useRef<Blob[]>([]);
  const pose = useRef<PoseLike | null>(null);
  const goodSince = useRef(0);
  const [err, setErr] = useState<string | null>(null);
  const [checks, setChecks] = useState<Checks>({ fps: "wait", body: "wait", side: "wait", fpsValue: null, live: "loading" });
  const [ready, setReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [secs, setSecs] = useState(0);
  const [result, setResult] = useState<{ url: string; file: File } | null>(null);

  const start = useCallback(async () => {
    setErr(null);
    if (!navigator.mediaDevices?.getUserMedia) { setErr("This browser can't use the camera. Use Upload instead, or open BowlIQ in Chrome or Safari."); return; }
    try {
      // ask for the fastest back camera; some cameras reject any frame-rate or size request, so fall back to plain video
      const s = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: "environment" },
        frameRate: { ideal: 120 }, width: { ideal: 1920 }, height: { ideal: 1080 } } })
        .catch((e: Error) => {
          if (e.name !== "OverconstrainedError") throw e;
          return navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: "environment" } } });
        });
      stream.current = s;
      const fps = s.getVideoTracks()[0]?.getSettings().frameRate ?? null;
      setChecks((c) => ({ ...c, fpsValue: fps, fps: fps == null ? "warn" : fps >= 59 ? "ok" : fps >= 29 ? "warn" : "bad" }));
      if (video.current) { video.current.srcObject = s; await video.current.play().catch(() => {}); }
    } catch (e) {
      const n = (e as Error).name;
      setErr(n === "NotAllowedError" ? "Camera permission was refused. Allow the camera for this site in the browser settings, or use Upload."
        : n === "NotFoundError" ? "No camera was found on this device. Use Upload instead." : `The camera couldn't start (${n}). Use Upload instead.`);
    }
  }, []);

  useEffect(() => {
    void start();
    let alive = true;
    (async () => {  // live pose check: optional, recording works without it
      try {
        const { FilesetResolver, PoseLandmarker } = await import("@mediapipe/tasks-vision");
        const files = await FilesetResolver.forVisionTasks("/mediapipe");
        const lm = await PoseLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: POSE_MODEL_URL, delegate: "GPU" },
          runningMode: "VIDEO", numPoses: 1 });
        if (!alive) { lm.close(); return; }
        pose.current = lm as unknown as PoseLike;
        setChecks((c) => ({ ...c, live: "on" }));
      } catch {
        if (alive) setChecks((c) => ({ ...c, live: "off", body: "warn", side: "warn" }));
      }
    })();
    return () => {
      alive = false;
      stream.current?.getTracks().forEach((t) => t.stop());
      pose.current?.close();
    };
  }, [start]);

  useEffect(() => {  // ~8 checks per second, drawing the detected skeleton over the preview
    let raf = 0, last = 0;
    const loop = (t: number) => {
      raf = requestAnimationFrame(loop);
      const v = video.current, c = canvas.current, p = pose.current;
      if (!v || !c || !p || v.readyState < 2 || t - last < 120) return;
      last = t;
      let lm: Lm[] | undefined;
      try { lm = p.detectForVideo(v, performance.now()).landmarks[0]; } catch { return; }
      const { body, side } = judge(lm);
      setChecks((ch) => ({ ...ch, body, side }));
      const g = c.getContext("2d");
      if (!g) return;
      c.width = c.clientWidth * devicePixelRatio;
      c.height = c.clientHeight * devicePixelRatio;
      g.clearRect(0, 0, c.width, c.height);
      if (!lm) return;
      // map normalised video coords into the letterboxed preview
      const vr = v.videoWidth / v.videoHeight, cr = c.width / c.height;
      const w = vr > cr ? c.width : c.height * vr, h = vr > cr ? c.width / vr : c.height;
      const ox = (c.width - w) / 2, oy = (c.height - h) / 2;
      g.lineWidth = 4 * devicePixelRatio;
      g.strokeStyle = body === "ok" && side === "ok" ? "#2BD576" : "#F5A524";
      for (const [a, b] of EDGES) {
        if (!lm[a] || !lm[b]) continue;
        g.beginPath(); g.moveTo(ox + lm[a].x * w, oy + lm[a].y * h); g.lineTo(ox + lm[b].x * w, oy + lm[b].y * h); g.stroke();
      }
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  useEffect(() => {  // green "Ready" once everything has held for a second
    const good = checks.body === "ok" && checks.side === "ok" && checks.fps !== "bad";
    if (!good) { goodSince.current = 0; setReady(false); return; }
    if (!goodSince.current) goodSince.current = Date.now();
    const t = setTimeout(() => setReady(Date.now() - goodSince.current >= 1000), 1050);
    return () => clearTimeout(t);
  }, [checks]);

  useEffect(() => {
    if (!recording) return;
    const t0 = Date.now();
    const iv = setInterval(() => setSecs(Math.floor((Date.now() - t0) / 1000)), 250);
    return () => clearInterval(iv);
  }, [recording]);

  const toggle = () => {
    if (recording) { rec.current?.stop(); return; }
    if (!stream.current) return;
    const mime = MIME.find((m) => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(m));
    if (!mime) { setErr("This browser can't record video. Film with the camera app and use Upload."); return; }
    chunks.current = [];
    const r = new MediaRecorder(stream.current, { mimeType: mime, videoBitsPerSecond: 12_000_000 });
    r.ondataavailable = (e) => { if (e.data.size) chunks.current.push(e.data); };
    r.onstop = () => {
      setRecording(false);
      const blob = new Blob(chunks.current, { type: mime.split(";")[0] });
      const ext = mime.startsWith("video/mp4") ? "mp4" : "webm";
      const file = new File([blob], `bowliq-session-${Date.now()}.${ext}`, { type: blob.type });
      setResult({ url: URL.createObjectURL(blob), file });
    };
    rec.current = r;
    r.start(1000);
    setSecs(0);
    setRecording(true);
  };

  const chip = (state: Check, label: string, hint: string) => (
    <span className={`chip ${state === "ok" ? "g" : state === "warn" ? "a" : state === "bad" ? "r" : ""}`} title={hint}>
      <span className="dot" style={{ width: 8, height: 8, background: "currentColor" }} />{label}
    </span>
  );

  if (err) return <div className="err" role="alert"><b>Camera unavailable.</b> <span className="mu">{err}</span></div>;
  if (result) {
    return (
      <div className="col" style={{ gap: 12 }}>
        <video src={result.url} controls playsInline style={{ width: "100%", maxHeight: "60vh", borderRadius: 12, background: "#000" }} />
        <p className="small mu">{secs} s recorded. BowlIQ will find every delivery in it; you can check them before analysis.</p>
        <div className="row">
          <button className="btn primary lg" onClick={() => onRecorded(result.file, checks.fpsValue)}>Use this recording</button>
          <button className="btn" onClick={() => { URL.revokeObjectURL(result.url); setResult(null); }}>Record again</button>
        </div>
      </div>
    );
  }
  return (
    <div className="col" style={{ gap: 12 }}>
      <div style={{ position: "relative", borderRadius: 14, overflow: "hidden", background: "#000", aspectRatio: "16 / 9", maxHeight: "70vh" }}>
        <video ref={video} muted playsInline autoPlay style={{ width: "100%", height: "100%", objectFit: "contain" }} aria-label="Camera preview" />
        <canvas ref={canvas} aria-hidden="true" style={{ position: "absolute", inset: 0, width: "100%", height: "100%" }} />
        <svg viewBox="0 0 160 90" preserveAspectRatio="xMidYMid meet" aria-hidden="true" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }}>
          <rect x="18" y="6" width="124" height="78" rx="3" fill="none" stroke={ready ? "#2BD576" : "rgba(255,255,255,.55)"} strokeWidth=".7" strokeDasharray="3 2" />
          <g fill="none" stroke="rgba(255,255,255,.35)" strokeWidth="1.4" strokeLinecap="round" transform="translate(80 80)">
            <circle cx="0" cy="-58" r="4.5" /><path d="M0 -53 L2 -32 M1 -50 L-7 -63 L-4 -72 M1 -50 L9 -42 M2 -32 L-6 -16 L-12 -12 M2 -32 L12 -18 L15 -10" />
          </g>
        </svg>
        <div className="row" style={{ position: "absolute", left: 10, top: 10, gap: 6 }}>
          {chip(checks.fps, checks.fpsValue ? `${Math.round(checks.fpsValue)} fps` : "fps", "60 fps or more is best; the browser reports what the camera gives")}
          {chip(checks.body, "Whole body", "Head and both feet inside the frame")}
          {chip(checks.side, "Side-on", "Stand the camera square to the crease")}
        </div>
        {ready && !recording && <span className="chip g" style={{ position: "absolute", right: 10, top: 10, background: "rgba(4,20,10,.75)", fontWeight: 700 }}>Ready</span>}
        {recording && <span className="chip r" role="status" style={{ position: "absolute", right: 10, top: 10, background: "rgba(40,4,4,.75)", fontWeight: 700 }}>● REC {secs}s</span>}
      </div>
      <div className="spread">
        <p className="small mu" style={{ flex: "1 1 260px" }}>
          {checks.live === "loading" ? "Starting the live framing check…" : checks.live === "off"
            ? "The live framing check isn't available here; line the bowler up with the outline yourself."
            : ready ? "Framing looks good. Start recording, then bowl your session." : "Line the bowler up with the outline: whole body in view, camera square to the crease."}
          {checks.fps === "warn" && " This camera gives under 60 fps in the browser: for the best timing, film with the camera app in slow motion and upload."}
        </p>
        <button className={`btn lg ${recording ? "danger" : "primary"}`} onClick={toggle} aria-pressed={recording}
          aria-label={recording ? "Stop recording" : "Start recording"} style={{ minWidth: 170 }}>
          <Icon name={recording ? "pause" : "rec"} />{recording ? "Stop" : ready ? "Record" : "Record anyway"}
        </button>
      </div>
    </div>
  );
}
