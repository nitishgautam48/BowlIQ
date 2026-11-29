"use client";
/* Filmstrip of the detected deliveries, to fix before analysis: preview, trim, split, merge, delete, add a missed ball. */
import { useEffect, useRef, useState } from "react";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { toApiError } from "@/lib/api";
import { type DeliveryRow, type SessionRow, addDelivery, analyseSession, deleteDelivery, mergeDeliveries, splitDelivery, sourceUrl,
  thumbUrl, trimDelivery } from "@/lib/product";

const sec = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;

export function Review({ s, deliveries, q, reload, setDeliveries }: {
  s: SessionRow; deliveries: DeliveryRow[]; q: string | null; reload: () => void; setDeliveries: (d: DeliveryRow[]) => void;
}) {
  const flash = useToast();
  const [sel, setSel] = useState<string[]>([]);
  const [open, setOpen] = useState<DeliveryRow | null>(null);
  const [del, setDel] = useState<DeliveryRow | null>(null);
  const [busy, setBusy] = useState(false);
  const [addAt, setAddAt] = useState("");
  const todo = deliveries.filter((d) => d.status !== "done");
  const longVideo = deliveries.some((d) => !d.clip) || deliveries.length === 0;

  const run = async (fn: () => Promise<unknown>, ok: string) => {
    setBusy(true);
    try { await fn(); flash(ok); setSel([]); reload(); } catch (e) { flash(toApiError(e).message); } finally { setBusy(false); }
  };
  const remove = async (d: DeliveryRow) => {
    setDel(null);
    const prev = deliveries;
    setDeliveries(deliveries.filter((x) => x.id !== d.id));  // optimistic
    try { await deleteDelivery(s.id, d.id); flash(`Ball ${d.number} removed`); reload(); }
    catch (e) { setDeliveries(prev); flash(toApiError(e).message); }
  };
  const adjacent = sel.length >= 2 && (() => {
    const idx = sel.map((id) => deliveries.findIndex((d) => d.id === id)).sort((a, b) => a - b);
    return idx.every((v, i) => !i || v === idx[i - 1] + 1) && sel.every((id) => !deliveries.find((d) => d.id === id)?.clip);
  })();

  return (
    <section className="col" style={{ gap: 14 }} aria-label="Check the detected deliveries">
      <div className="card spread" style={{ background: "color-mix(in srgb, var(--accent) 8%, var(--s1))" }}>
        <div className="col" style={{ gap: 4, flex: "1 1 320px" }}>
          <b>{deliveries.length ? `${deliveries.length} ${deliveries.length === 1 ? "delivery" : "deliveries"} found` : "No deliveries found"}</b>
          <span className="small mu">Check each one before analysis: remove anything that isn&apos;t a delivery, split two balls caught together, merge a ball cut in half, or trim the clip.</span>
        </div>
        <button className="btn primary lg" disabled={busy || !todo.length} onClick={() => run(() => analyseSession(s.id), "Analysis started")}>
          <Icon name="spark" />Analyse {todo.length} {todo.length === 1 ? "ball" : "balls"}
        </button>
      </div>
      {s.message && !deliveries.length && <div className="warnbox small">{s.message}</div>}
      {sel.length > 0 && (
        <div className="row" role="toolbar" aria-label="Selected deliveries" style={{ gap: 8 }}>
          <span className="small">{sel.length} selected</span>
          <button className="btn sm" disabled={!adjacent || busy} onClick={() => run(() => mergeDeliveries(s.id, sel), "Merged")}
            title={adjacent ? "Merge into one delivery" : "Select neighbouring balls from the session video to merge"}><Icon name="merge" size={16} />Merge</button>
          <button className="btn sm ghost" onClick={() => setSel([])}>Clear</button>
        </div>
      )}
      <ol className="strip" style={{ listStyle: "none", margin: 0, padding: "0 0 8px" }} aria-label="Filmstrip" tabIndex={0}>
        {deliveries.map((d) => {
          const on = sel.includes(d.id);
          return (
            <li key={d.id} className="card col" style={{ width: 220, padding: 10, gap: 8, borderColor: on ? "var(--gtx)" : undefined }}>
              <button className="col" onClick={() => setOpen(d)} aria-label={`Preview ball ${d.number}`}
                style={{ all: "unset", cursor: "pointer", position: "relative", borderRadius: 8, overflow: "hidden", background: "#000", aspectRatio: "16 / 9" }}>
                {q ? <img src={thumbUrl(s.id, d.id, q, d.release_s != null && d.end_s > d.start_s ? (d.release_s - d.start_s) / (d.end_s - d.start_s) : 0.5)}
                  alt="" loading="lazy" style={{ width: "100%", height: "100%", objectFit: "cover" }} /> : <span className="skel" style={{ position: "absolute", inset: 0 }} />}
                <span className="chip" style={{ position: "absolute", left: 6, top: 6, background: "rgba(0,0,0,.7)", color: "#fff" }}>#{d.number}</span>
                <span style={{ position: "absolute", right: 6, bottom: 6, background: "rgba(0,0,0,.7)", color: "#fff", borderRadius: 6, padding: "1px 6px" }} className="xs mono">
                  {(d.end_s - d.start_s).toFixed(1)} s</span>
              </button>
              <div className="spread" style={{ flexWrap: "nowrap" }}>
                <label className="row xs" style={{ gap: 6 }}>
                  <input type="checkbox" checked={on} onChange={(e) => setSel(e.target.checked ? [...sel, d.id] : sel.filter((x) => x !== d.id))} />
                  {d.clip ? `Clip ${d.number}` : sec(d.start_s)}
                </label>
                <span className={`xs ${d.detect_confidence === "low" ? "a" : "mu"}`} title={d.detect_reason ?? undefined}>
                  {d.status === "failed" ? "Failed" : d.detect_confidence === "manual" ? "Added by you" : d.detect_confidence && d.detect_confidence !== "clip" ? `${d.detect_confidence} confidence` : ""}
                </span>
              </div>
              <div className="row" style={{ gap: 4 }}>
                <button className="btn sm ghost" onClick={() => setOpen(d)} aria-label={`Trim or split ball ${d.number}`}><Icon name="scissors" size={15} />Edit</button>
                <button className="btn sm ghost" onClick={() => setDel(d)} aria-label={`Remove ball ${d.number}`}><Icon name="trash" size={15} /></button>
              </div>
            </li>
          );
        })}
      </ol>
      {longVideo && s.source_duration_s ? (
        <form className="row" style={{ gap: 8 }} onSubmit={(e) => {
          e.preventDefault();
          const v = parseTime(addAt);
          if (v == null) { flash("Type a time like 1:23.5"); return; }
          void run(() => addDelivery(s.id, v), "Ball added");
          setAddAt("");
        }}>
          <label className="small mu" htmlFor="add-at">Missed a ball? Release time in the video</label>
          <input id="add-at" className="input" placeholder="1:23.5" value={addAt} onChange={(e) => setAddAt(e.target.value)} style={{ width: 110, padding: "6px 10px" }} />
          <button className="btn sm" disabled={busy || !addAt}><Icon name="plus" size={15} />Add</button>
        </form>
      ) : null}
      {open && q && <Editor s={s} d={open} q={q} onClose={() => setOpen(null)}
        onTrim={(a, b) => { setOpen(null); void run(() => trimDelivery(s.id, open.id, a, b), `Ball ${open.number} trimmed`); }}
        onSplit={(t) => { setOpen(null); void run(() => splitDelivery(s.id, open.id, t), `Ball ${open.number} split in two`); }} />}
      {del && <ConfirmDialog title={`Remove ball ${del.number}?`} body="It won't be analysed or counted in this session." confirmLabel="Remove" danger
        onConfirm={() => remove(del)} onCancel={() => setDel(null)} />}
    </section>
  );
}

function parseTime(t: string): number | null {
  const m = t.trim().match(/^(?:(\d+):)?(\d+(?:\.\d+)?)$/);
  if (!m) return null;
  return (m[1] ? Number(m[1]) * 60 : 0) + Number(m[2]);
}

/** Preview one delivery with trim handles and a split point. Times are seconds in its source video. */
function Editor({ s, d, q, onClose, onTrim, onSplit }: {
  s: SessionRow; d: DeliveryRow; q: string; onClose: () => void; onTrim: (a: number, b: number) => void; onSplit: (t: number) => void;
}) {
  const v = useRef<HTMLVideoElement>(null);
  const pad = d.clip ? 0 : 2;
  const lo = Math.max(0, d.start_s - pad);
  const [dur, setDur] = useState<number>(d.end_s + pad);
  const hi = Math.min(dur, d.end_s + pad);
  const [a, setA] = useState(d.start_s);
  const [b, setB] = useState(d.end_s);
  const [t, setT] = useState(d.start_s);
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  const seek = (x: number) => { if (v.current) v.current.currentTime = x; setT(x); };
  const changed = Math.abs(a - d.start_s) > 0.05 || Math.abs(b - d.end_s) > 0.05;
  const canSplit = t > d.start_s + 1 && t < d.end_s - 1;
  return (
    <div className="overlay" onClick={onClose} role="presentation">
      <div className="dialog col" role="dialog" aria-modal="true" aria-labelledby="ed-title" onClick={(e) => e.stopPropagation()} style={{ gap: 12, maxWidth: 760 }}>
        <div className="spread"><h2 id="ed-title" style={{ fontSize: 20 }}>Ball {d.number}</h2>
          <button className="btn sm ghost" onClick={onClose} aria-label="Close"><Icon name="x" size={16} /></button></div>
        <video ref={v} src={`${sourceUrl(s.id, d.id, q)}#t=${d.start_s}`} controls muted playsInline preload="auto"
          style={{ width: "100%", borderRadius: 10, background: "#000", maxHeight: "50vh" }}
          onLoadedMetadata={(e) => { setDur(e.currentTarget.duration || dur); e.currentTarget.currentTime = d.start_s; }}
          onTimeUpdate={(e) => { const x = e.currentTarget.currentTime; setT(x); if (x > b) { e.currentTarget.currentTime = a; } }} />
        <div className="col" style={{ gap: 6 }}>
          <label className="xs mu" htmlFor="ed-a">Start <b className="mono">{sec(a)}</b></label>
          <input id="ed-a" type="range" min={lo} max={hi} step={0.05} value={a} onChange={(e) => { const x = Math.min(Number(e.target.value), b - 1); setA(x); seek(x); }} />
          <label className="xs mu" htmlFor="ed-b">End <b className="mono">{sec(b)}</b></label>
          <input id="ed-b" type="range" min={lo} max={hi} step={0.05} value={b} onChange={(e) => { const x = Math.max(Number(e.target.value), a + 1); setB(x); seek(x); }} />
        </div>
        <p className="xs mu">Playing loops between start and end. To split two balls caught together, pause between them and press Split here. Now at <span className="mono">{sec(t)}</span>.</p>
        <div className="row" style={{ justifyContent: "flex-end", gap: 8 }}>
          <button className="btn" disabled={!canSplit} onClick={() => onSplit(t)} title={canSplit ? "" : "Pause at least a second inside the clip"}><Icon name="split" size={16} />Split here</button>
          <button className="btn primary" disabled={!changed} onClick={() => onTrim(a, b)}><Icon name="scissors" size={16} />Save trim</button>
        </div>
      </div>
    </div>
  );
}
