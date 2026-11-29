"use client";
/* Capture: Record (camera) or Upload (one long nets video, or several clips with a queue). Either way a session is
   created and the video goes in "review" mode: the detected deliveries appear as a filmstrip to check first. */
import dynamic from "next/dynamic";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ErrorBox } from "@/components/Common";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { FilmingGuide } from "@/components/product/FilmingGuide";
import { today } from "@/components/product/bits";
import { type ApiError, toApiError } from "@/lib/api";
import { createSession, uploadToSession } from "@/lib/product";

const Recorder = dynamic(() => import("@/components/capture/Recorder").then((m) => m.Recorder), {
  ssr: false, loading: () => <div className="skel" style={{ aspectRatio: "16 / 9" }} aria-label="Starting the camera" />,
});
const CLIP_MAX_S = 30;
const LONG_MAX_S = 600;
interface Item { id: string; file: File; duration: number | null; error?: string }

function duration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const v = document.createElement("video");
    v.preload = "metadata";
    const url = URL.createObjectURL(file);
    const done = (d: number | null) => { URL.revokeObjectURL(url); resolve(d); };
    v.onloadedmetadata = () => done(Number.isFinite(v.duration) ? v.duration : null);
    v.onerror = () => done(null);
    v.src = url;
  });
}

const mb = (b: number) => `${(b / 1024 / 1024).toFixed(b > 100e6 ? 0 : 1)} MB`;
const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}`;

function CaptureInner() {
  const router = useRouter();
  const params = useSearchParams();
  const flash = useToast();
  const [tab, setTab] = useState<"record" | "upload">(params.get("tab") === "record" ? "record" : "upload");
  const [date, setDate] = useState(today());
  const [type, setType] = useState<"nets" | "match">("nets");
  const [items, setItems] = useState<Item[]>([]);
  const [drag, setDrag] = useState(false);
  const [busy, setBusy] = useState<{ pct: number; label: string } | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const abort = useRef<AbortController | null>(null);
  const pick = useRef<HTMLInputElement>(null);
  useEffect(() => () => abort.current?.abort(), []);

  const add = async (files: FileList | File[]) => {
    const list = Array.from(files).filter((f) => /\.(mp4|mov|webm)$/i.test(f.name) || f.type.startsWith("video/"));
    if (list.length < Array.from(files).length) flash("Only MP4, MOV or WebM videos can be added.");
    const fresh: Item[] = list.map((f) => ({ id: `${f.name}-${f.size}-${f.lastModified}`, file: f, duration: null }));
    setItems((cur) => [...cur, ...fresh.filter((n) => !cur.some((c) => c.id === n.id))]);
    for (const it of fresh) {
      const d = await duration(it.file);
      setItems((cur) => cur.map((c) => (c.id === it.id ? { ...c, duration: d } : c)));
    }
  };
  const long = items.length === 1 && (items[0].duration ?? 0) > CLIP_MAX_S;
  const problems = items.map((it) =>
    it.duration == null ? null : items.length > 1 && it.duration > CLIP_MAX_S ? `Over ${CLIP_MAX_S} s: upload long videos on their own.`
      : it.duration > LONG_MAX_S ? "Longer than 10 minutes: split it into parts." : null);
  const canGo = items.length > 0 && items.length <= 20 && items.every((it) => it.duration != null) && problems.every((p) => !p);

  const go = async (files: File[], mode: "video" | "clips", fps?: number | null) => {
    setErr(null);
    setBusy({ pct: 0, label: "Creating the session…" });
    abort.current = new AbortController();
    try {
      const s = await createSession({ date, type });
      setBusy({ pct: 0, label: "Uploading…" });
      await uploadToSession(s.id, files, mode, { review: true, fps: fps ?? undefined },
        (f) => setBusy({ pct: Math.round(f * 100), label: f < 1 ? "Uploading…" : "Processing…" }), abort.current.signal);
      flash(mode === "video" ? "Uploaded. Finding your deliveries…" : "Uploaded. Check your clips before analysis.");
      router.push(`/sessions/${s.id}`);
    } catch (e) {
      setErr(toApiError(e));
      setBusy(null);
    }
  };

  return (
    <div className="col" style={{ gap: 16, maxWidth: 960 }}>
      <div className="spread">
        <div className="seg" role="tablist" aria-label="Capture mode">
          <button role="tab" aria-selected={tab === "record"} onClick={() => setTab("record")}>Record</button>
          <button role="tab" aria-selected={tab === "upload"} onClick={() => setTab("upload")}>Upload</button>
        </div>
        <div className="row" style={{ gap: 8 }}>
          <label className="xs mu" htmlFor="cap-date">Date</label>
          <input id="cap-date" type="date" className="input" value={date} max={today()} onChange={(e) => setDate(e.target.value)} style={{ width: 160, padding: "6px 10px" }} />
          <div className="seg" role="group" aria-label="Session type">
            <button aria-pressed={type === "nets"} onClick={() => setType("nets")}>Nets</button>
            <button aria-pressed={type === "match"} onClick={() => setType("match")}>Match</button>
          </div>
        </div>
      </div>
      {err && <ErrorBox error={err} />}
      {busy && (
        <div className="card col" style={{ gap: 10 }} role="status" aria-live="polite">
          <div className="spread"><b>{busy.label}</b><span className="mono">{busy.pct}%</span></div>
          <div className="bar"><div style={{ width: `${busy.pct}%` }} /></div>
          <div><button className="btn sm" onClick={() => abort.current?.abort()}>Cancel</button></div>
        </div>
      )}
      {!busy && tab === "record" && (
        <section className="card col" style={{ gap: 12 }} aria-label="Record with the camera">
          <Recorder onRecorded={(file, fps) => go([file], "video", fps)} />
          <details><summary className="small">How to set up the camera</summary><div style={{ marginTop: 12 }}><FilmingGuide /></div></details>
        </section>
      )}
      {!busy && tab === "upload" && (
        <section className="col" style={{ gap: 12 }} aria-label="Upload videos">
          <div className={`dz ${drag ? "drag" : ""}`} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); void add(e.dataTransfer.files); }}
            onClick={() => pick.current?.click()} role="button" tabIndex={0} onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") pick.current?.click(); }}
            aria-label="Add videos: drop them here or press Enter to choose files" style={{ padding: 36, cursor: "pointer" }}>
            <Icon name="upload" size={32} color="var(--fa)" />
            <p style={{ marginTop: 8 }}><b>Drop a nets video or several clips</b></p>
            <p className="small mu">One video up to 10 minutes (BowlIQ finds each delivery), or up to 20 clips of one delivery each. MP4, MOV or WebM.</p>
            <input ref={pick} type="file" accept="video/mp4,video/quicktime,video/webm,.mp4,.mov,.webm" multiple hidden onChange={(e) => { if (e.target.files) void add(e.target.files); e.target.value = ""; }} />
          </div>
          {items.length > 0 && (
            <div className="card col" style={{ gap: 0, padding: 0 }}>
              <div className="spread" style={{ padding: "12px 16px", borderBottom: "1px solid var(--line)" }}>
                <b className="small">{long ? "One session video" : `${items.length} ${items.length === 1 ? "clip" : "clips"}`}</b>
                <button className="btn sm ghost" onClick={() => setItems([])}>Clear</button>
              </div>
              <ul style={{ listStyle: "none", margin: 0, padding: 0 }}>
                {items.map((it, i) => (
                  <li key={it.id} className="spread" style={{ padding: "10px 16px", borderBottom: "1px solid var(--line)", flexWrap: "nowrap" }}>
                    <div className="row" style={{ gap: 10, flexWrap: "nowrap", minWidth: 0 }}>
                      <Icon name="film" color="var(--fa)" />
                      <div style={{ minWidth: 0 }}>
                        <div className="small" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{it.file.name}</div>
                        <div className={problems[i] ? "xs r" : "xs mu"}>{mb(it.file.size)} · {it.duration == null ? "reading…" : mmss(it.duration)}{problems[i] ? ` · ${problems[i]}` : ""}</div>
                      </div>
                    </div>
                    <button className="btn sm ghost" aria-label={`Remove ${it.file.name}`} onClick={() => setItems((c) => c.filter((x) => x.id !== it.id))}><Icon name="x" size={16} /></button>
                  </li>
                ))}
              </ul>
              <div className="spread" style={{ padding: "12px 16px" }}>
                <span className="xs mu">{long ? "BowlIQ will find each delivery; you check them before analysis." : "Each clip becomes one delivery; you check them before analysis."}</span>
                <button className="btn primary" disabled={!canGo} onClick={() => go(items.map((i) => i.file), long ? "video" : "clips")}>Upload and find deliveries</button>
              </div>
            </div>
          )}
          <details className="card"><summary className="small">How to film</summary><div style={{ marginTop: 12 }}><FilmingGuide /></div></details>
          <p className="xs mu">One clip, one quick report? The <Link href="/new">single-clip analysis</Link> is still here.</p>
        </section>
      )}
    </div>
  );
}

export default function CapturePage() {
  return (
    <AppShell title="Capture">
      <Suspense fallback={null}><CaptureInner /></Suspense>
    </AppShell>
  );
}
