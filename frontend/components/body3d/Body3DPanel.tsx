"use client";
/* "3D body" card on the results page: the delivery's reconstructed 3D body (React Three Fiber, loaded on demand),
   synced with the 2D video on one timeline. Falls back to the stick figure where WebGL isn't available. */
import dynamic from "next/dynamic";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { body3dUrl, getDebugPose3d, getDeliveries, getLinks, videoUrl } from "@/lib/api";
import { type Body3D, hasWebGL } from "@/lib/body3d";
import { subscribeFrame } from "@/lib/frameBus";
import { frameToTime, timeToFrameExact } from "@/lib/frames";
import type { AnalysisResult } from "@/types/analysis";
import { type Pose3D, Skeleton3D } from "@/components/Skeleton3D";
import { Timeline } from "@/components/body3d/Timeline";
import type { Overlays, Preset } from "@/components/body3d/Viewer";

function ViewerSkeleton() {
  return (
    <div aria-label="Loading the 3D body" role="status"
      style={{ width: "100%", height: "100%", borderRadius: 12, background: "linear-gradient(110deg, var(--s2) 30%, var(--s3) 50%, var(--s2) 70%)",
        backgroundSize: "200% 100%", animation: "b3shimmer 1.4s linear infinite", display: "grid", placeItems: "center" }}>
      <span className="xs mu">Loading the 3D body…</span>
      <style>{"@keyframes b3shimmer{from{background-position:200% 0}to{background-position:-200% 0}}"}</style>
    </div>
  );
}

const Viewer = dynamic(() => import("@/components/body3d/Viewer"), { ssr: false, loading: () => <ViewerSkeleton /> });

const PRESETS: { id: Preset; label: string }[] = [
  { id: "side", label: "Side" }, { id: "front", label: "Front" }, { id: "top", label: "Top" }, { id: "behind", label: "Behind bowler" },
];
const OVERLAYS: { id: keyof Overlays; label: string }[] = [
  { id: "angles", label: "Angles" }, { id: "trail", label: "Wrist path" }, { id: "com", label: "Centre of mass" },
  { id: "heat", label: "Joint speed" }, { id: "contacts", label: "Foot contacts" },
];

function cssVar(name: string, fallback: string): string {
  if (typeof window === "undefined") return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

export function Body3DPanel({ result, mediaQ, defaultOpen = false }: { result: AnalysisResult; mediaQ: string | null; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <section className="card" style={{ padding: 0 }} aria-label="3D body">
      <button onClick={() => setOpen(!open)} aria-expanded={open} className="spread"
        style={{ width: "100%", background: "none", border: 0, padding: "18px 20px" }}>
        <span><b>Video + 3D</b> <span className="mu small">· the 2D video and the 3D body on one timeline</span></span>
        <span className="small mu">{open ? "Hide" : "Open"}</span>
      </button>
      {open && mediaQ && <Body3DInner result={result} mediaQ={mediaQ} />}
    </section>
  );
}

function Body3DInner({ result, mediaQ }: { result: AnalysisResult; mediaQ: string }) {
  const v = result.recomputed_at;
  const [body, setBody] = useState<Body3D | null>(null);
  const [missing, setMissing] = useState<string | null>(null);
  const [webgl] = useState(() => hasWebGL());
  const [pose, setPose] = useState<Pose3D | null>(null);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(0.25);
  const [preset, setPreset] = useState<Preset>("side");
  const [ov, setOv] = useState<Overlays>({ angles: true, trail: true, com: false, heat: false, contacts: true });
  const [ghostMode, setGhostMode] = useState<"off" | "best" | "previous">("off");
  // over / round the wicket can't be told reliably from one camera: over by default, remembered on this device
  const [wicket, setWicket] = useState<"over" | "round">(() => {
    try { return localStorage.getItem("bowliq.wicket") === "round" ? "round" : "over"; } catch { return "over"; }
  });
  const chooseWicket = (w: "over" | "round") => { setWicket(w); try { localStorage.setItem("bowliq.wicket", w); } catch { /* private mode */ } };
  const [ghost, setGhost] = useState<{ body: Body3D; glbUrl: string; label: string } | null>(null);
  const [ghostMsg, setGhostMsg] = useState<string | null>(null);
  const vid = useRef<HTMLVideoElement>(null);
  const [videoOk, setVideoOk] = useState(true);
  const colors = useMemo(() => ({ bg: cssVar("--s2", "#16191D"), ground: cssVar("--s3", "#1E2227") }), []);

  useEffect(() => {
    let alive = true;
    fetch(body3dUrl(result.id, "json", mediaQ, v)).then(async (r) => {
      if (!alive) return;
      if (!r.ok) { setMissing("There's no 3D body for this delivery yet. Recompute it (3D needs PyTorch — see the README)."); return; }
      const b = (await r.json()) as Body3D;
      setBody(b);
      setFrame(b.events.ffc.frame);
      if (b.reliable === false) {  // look from where the camera was, where the 3D matches the video; no side-on angles
        setPreset(b.camera_view === "behind" ? "behind" : b.camera_view === "front-on" ? "front" : "side");
        setOv((o) => ({ ...o, angles: false }));
      }
    }).catch(() => alive && setMissing("The 3D body couldn't be loaded."));
    return () => { alive = false; };
  }, [result.id, mediaQ, v]);

  useEffect(() => {  // no WebGL: the stick figure instead
    if (webgl) return;
    getDebugPose3d(result.id).then(setPose).catch(() => setPose(null));
  }, [webgl, result.id]);

  // the video is the clock while playing. The served video repeats frames inside the slow-motion window, so video time
  // ↔ analysis frame goes through the same piecewise mapping as the main player (lib/frames.ts).
  const toVideo = useCallback((f: number) => {
    const el = vid.current;
    if (!el || !body || !videoOk) return;
    el.currentTime = frameToTime(body.window[0] + f, result.video);
  }, [body, videoOk, result.video]);

  useEffect(() => {
    if (!body) return;
    const el = vid.current;
    let raf = 0, last = performance.now();
    const end = body.frames - 1;
    if (!playing) { el?.pause(); return; }
    if (el && videoOk) {
      el.playbackRate = speed;
      if (frame >= end) toVideo(0);
      const startT = frameToTime(body.window[0], result.video);
      void el.play().catch(() => setVideoOk(false));
      const tick = () => {
        const f = timeToFrameExact(el.currentTime, result.video) - body.window[0];
        if (f >= end) { el.currentTime = startT; setFrame(0); }
        else setFrame(Math.max(0, f));
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    } else {  // no video: our own clock at the analysis frame rate
      const tick = (t: number) => {
        const dt = (t - last) / 1000;
        last = t;
        setFrame((x) => { const n = x + dt * body.fps * speed; return n >= end ? 0 : n; });
        raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    }
    return () => cancelAnimationFrame(raf);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, speed, body, videoOk]);

  const seek = (f: number) => { setFrame(f); toVideo(f); };

  // follow the main video player: while it plays or is stepped, the 3D body shows the same analysis frame (one state
  // update per animation frame at most; the panel's own video is moved only when the main player stops, so two videos
  // aren't decoding at once)
  const [follow, setFollow] = useState(true);
  useEffect(() => {
    if (!body || !follow) return;
    let pending: { f: number; playing: boolean } | null = null, raf = 0;
    const flush = () => {
      raf = 0;
      if (!pending) return;
      const f = Math.max(0, Math.min(body.frames - 1, pending.f - body.window[0]));
      setFrame(f);
      if (!pending.playing) toVideo(f);
      else vid.current?.pause();
      pending = null;
    };
    return subscribeFrame(result.id, (f, isPlaying) => {
      if (playing) return;  // the 3D panel's own Play is in charge
      pending = { f, playing: isPlaying };
      if (!raf) raf = requestAnimationFrame(flush);
    });
  }, [body, follow, playing, result.id, toVideo]);

  // ghost: the bowler's fastest other delivery, or the one before this one
  useEffect(() => {
    if (ghostMode === "off" || !body) { setGhost(null); setGhostMsg(null); return; }
    let alive = true;
    (async () => {
      setGhostMsg("Finding a delivery to compare…");
      const list = (await getDeliveries(result.bowler_name)).filter((d) => d.id !== result.id);
      const pick = ghostMode === "best"
        ? [...list].filter((d) => d.ball_speed_kmh != null).sort((a, b) => (b.ball_speed_kmh ?? 0) - (a.ball_speed_kmh ?? 0))[0] ?? list[0]
        : list.filter((d) => d.created_at < result.created_at).sort((a, b) => b.created_at.localeCompare(a.created_at))[0];
      if (!pick) { alive && setGhostMsg("No other delivery of this bowler to compare with yet."); return; }
      const q = (await getLinks(pick.id)).query;
      const r = await fetch(body3dUrl(pick.id, "json", q));
      if (!r.ok) { alive && setGhostMsg("That delivery has no 3D body (recompute it first)."); return; }
      const gb = (await r.json()) as Body3D;
      if (!alive) return;
      setGhost({ body: gb, glbUrl: body3dUrl(pick.id, "glb", q), label: ghostMode === "best"
        ? `fastest other ball${pick.ball_speed_kmh ? ` (${pick.ball_speed_kmh.toFixed(0)} km/h)` : ""}` : "the previous delivery" });
      setGhostMsg(null);
    })().catch(() => alive && setGhostMsg("The comparison delivery couldn't be loaded."));
    return () => { alive = false; };
  }, [ghostMode, body, result.bowler_name, result.id, result.created_at]);

  if (missing) return <p className="small mu" style={{ padding: "0 20px 20px" }}>{missing}</p>;
  if (!body) return <div style={{ height: 420, padding: "0 20px 20px" }}><ViewerSkeleton /></div>;
  const markers = [
    { label: "BFC", frame: body.events.bfc.frame, color: "#38BDF8" },
    { label: "FFC", frame: body.events.ffc.frame, color: "#F87171" },
    { label: "Release", frame: body.events.release.frame, color: "#2BD576" },
  ];
  return (
    <div className="col" style={{ gap: 12, padding: "0 20px 20px" }}>
      {body.reliable === false && (
        <div className="warnbox small" role="note">
          <b>3D isn&apos;t reliable for this clip.</b> {body.notes.find((n) => /stride|Filmed/.test(n)) ??
            "The depth along the pitch couldn't be recovered from this camera angle."}
        </div>
      )}
      <div className="row" style={{ gap: 12, flexWrap: "wrap", alignItems: "stretch" }}>
        <div style={{ flex: "2 1 420px", minWidth: 0, height: 440, borderRadius: 12, overflow: "hidden", position: "relative" }}>
          {webgl ? (
            <Viewer body={body} glbUrl={body3dUrl(result.id, "glb", mediaQ, v)} frame={frame} preset={preset} overlays={ov}
              ghost={ghost} background={colors.bg} ground={colors.ground} wicket={wicket} />
          ) : pose ? (
            <div className="col" style={{ gap: 6 }}>
              <p className="xs mu" style={{ margin: 0 }}>3D graphics (WebGL) aren&apos;t available in this browser: showing the skeleton instead.</p>
              <Skeleton3D data={pose} frame={body.window[0] + Math.round(frame)} />
            </div>
          ) : <p className="small mu">3D graphics (WebGL) aren&apos;t available in this browser.</p>}
          <span className="xs" style={{ position: "absolute", top: 10, left: 12, background: "rgba(10,11,13,0.7)", color: "#ECEDEE",
            padding: "2px 8px", borderRadius: 6 }}>{body.label}{body.measured ? " · two cameras" : ""}</span>
        </div>
        {videoOk && (
          <video ref={vid} src={videoUrl(result.id, mediaQ, true, v)} muted playsInline preload="auto"
            onLoadedMetadata={() => toVideo(Math.round(frame))} onError={() => setVideoOk(false)}
            aria-label="The delivery video, synced with the 3D body"
            style={{ flex: "1 1 260px", minWidth: 0, maxHeight: 440, borderRadius: 12, background: "#000", objectFit: "contain" }} />
        )}
      </div>
      <Timeline frame={frame} frames={body.frames} fps={body.fps} playing={playing} speed={speed} markers={markers}
        onFrame={seek} onPlay={setPlaying} onSpeed={setSpeed} />
      <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
        <span className="xs mu">View</span>
        {PRESETS.map((p) => (
          <button key={p.id} className="btn sm" aria-pressed={preset === p.id} onClick={() => setPreset(p.id)}
            style={preset === p.id ? { borderColor: "var(--accent)" } : undefined}>{p.label}</button>
        ))}
        <label className="row xs" style={{ gap: 6, marginLeft: 8 }} title="The 3D body moves with the main video player above">
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} />Follow main video
        </label>
        <div className="seg" role="group" aria-label="Over or round the wicket" style={{ marginLeft: 8 }}>
          <button aria-pressed={wicket === "over"} onClick={() => chooseWicket("over")}>Over the wicket</button>
          <button aria-pressed={wicket === "round"} onClick={() => chooseWicket("round")}>Round</button>
        </div>
        <span className="xs mu" style={{ marginLeft: 8 }}>Show</span>
        {OVERLAYS.map((o) => (
          <label key={o.id} className="xs row" style={{ gap: 4, alignItems: "center" }}>
            <input type="checkbox" checked={ov[o.id]} onChange={(e) => setOv({ ...ov, [o.id]: e.target.checked })} />{o.label}
          </label>
        ))}
        <label className="xs mu row" style={{ gap: 4, alignItems: "center", marginLeft: 8 }}>
          Ghost
          <select value={ghostMode} onChange={(e) => setGhostMode(e.target.value as typeof ghostMode)} aria-label="Ghost comparison">
            <option value="off">Off</option><option value="best">Best ball</option><option value="previous">Previous ball</option>
          </select>
        </label>
      </div>
      {(ghost || ghostMsg) && (
        <p className="xs mu" style={{ margin: 0 }}>{ghostMsg ?? `Ghost (blue): ${ghost?.label}, lined up at release.`}</p>
      )}
      <p className="xs fa" style={{ margin: 0 }}>
        Scale: {body.scale.height_source}. {body.source === "lifted"
          ? "Body shape is stylised: it is driven by the skeleton BowlIQ measures (install GVHMR for a full body model — README → 3D body)."
          : body.source === "measured" ? "Measured 3D: triangulated from two synced, calibrated cameras." : "Body model: GVHMR (SMPL-X)."}
        {" "}Drag to orbit, scroll to zoom.
      </p>
    </div>
  );
}
