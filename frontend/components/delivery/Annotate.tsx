"use client";
/* Draw on any frame of a delivery (line, angle, circle, freehand, text) and pin comments to frames. Drawings are saved
   per delivery (autosaved); comments are listed by frame. Read-only mode is used on public share pages. */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { frameUrl, toApiError } from "@/lib/api";
import { type Annotation, type AnnotationKind, type Comment, addComment, deleteComment, getAnnotations, getComments, putAnnotations } from "@/lib/product";

type P = [number, number];
const TOOLS: { id: AnnotationKind; label: string; icon: string; hint: string }[] = [
  { id: "line", label: "Line", icon: "line", hint: "Drag to draw a line" },
  { id: "angle", label: "Angle", icon: "angle", hint: "Click three points: end, vertex, end" },
  { id: "circle", label: "Circle", icon: "circle", hint: "Drag from the centre outwards" },
  { id: "freehand", label: "Draw", icon: "pencil", hint: "Drag to draw freely" },
  { id: "text", label: "Text", icon: "text", hint: "Click where the label goes" },
];
const COLORS = ["#2BD576", "#F5A524", "#F31260", "#38BDF8", "#FFFFFF"];
const uid = () => Math.random().toString(36).slice(2, 10);

export function Annotate({ aid, q, frames, aspect, marks, readOnly = false, initial }: {
  aid: string; q: string | null; frames: number; aspect: number; marks: { label: string; frame: number }[];
  readOnly?: boolean; initial?: { annotations: Annotation[]; comments: Comment[] };
}) {
  const flash = useToast();
  const [frame, setFrame] = useState(marks.find((m) => m.label === "Release")?.frame ?? 0);
  const [items, setItems] = useState<Annotation[]>(initial?.annotations ?? []);
  const [comments, setComments] = useState<Comment[]>(initial?.comments ?? []);
  const [tool, setTool] = useState<AnnotationKind>("line");
  const [color, setColor] = useState(COLORS[0]);
  const [draft, setDraft] = useState<P[] | null>(null);
  const [saved, setSaved] = useState<"saved" | "saving" | "error">("saved");
  const [text, setText] = useState("");
  const [loaded, setLoaded] = useState(!!initial);
  const svg = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const saveT = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    if (initial) return;
    Promise.all([getAnnotations(aid), getComments(aid)]).then(([a, c]) => { setItems(a.items); setComments(c.items); setLoaded(true); })
      .catch(() => setLoaded(true));
  }, [aid, initial]);

  const persist = useCallback((next: Annotation[]) => {
    setItems(next);
    if (readOnly) return;
    setSaved("saving");
    if (saveT.current) clearTimeout(saveT.current);
    saveT.current = setTimeout(() => {
      putAnnotations(aid, next).then(() => setSaved("saved")).catch((e) => { setSaved("error"); flash(`Drawing not saved: ${toApiError(e).message}`); });
    }, 700);
  }, [aid, readOnly, flash]);

  const pt = (e: React.PointerEvent): P => {
    const r = svg.current!.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
  };
  const commit = (kind: AnnotationKind, points: P[], t?: string) =>
    persist([...items, { id: uid(), frame, kind, points, color, text: t ?? null }]);

  const down = (e: React.PointerEvent) => {
    if (readOnly) return;
    const p = pt(e);
    if (tool === "text") {
      const t = window.prompt("Label text");
      if (t && t.trim()) commit("text", [p], t.trim().slice(0, 120));
      return;
    }
    if (tool === "angle") {
      const next = [...(draft ?? []), p];
      if (next.length === 3) { commit("angle", next); setDraft(null); } else setDraft(next);
      return;
    }
    (e.target as Element).setPointerCapture?.(e.pointerId);
    dragging.current = true;
    setDraft([p, p]);
  };
  const move = (e: React.PointerEvent) => {
    if (!dragging.current || !draft) return;
    const p = pt(e);
    setDraft(tool === "freehand" ? [...draft, p] : [draft[0], p]);
  };
  const up = () => {
    if (!dragging.current || !draft) return;
    dragging.current = false;
    const [a, b] = [draft[0], draft[draft.length - 1]];
    if (Math.hypot(a[0] - b[0], a[1] - b[1]) > 0.01) commit(tool, tool === "freehand" ? simplify(draft) : [a, b]);
    setDraft(null);
  };

  const here = items.filter((i) => i.frame === frame);
  const marked = useMemo(() => new Set([...items.map((i) => i.frame), ...comments.map((c) => c.frame)]), [items, comments]);
  const onKey = (e: React.KeyboardEvent) => {
    if ((e.target as HTMLElement).tagName === "INPUT" || (e.target as HTMLElement).tagName === "TEXTAREA") return;
    if (e.key === "ArrowRight") { setFrame((f) => Math.min(frames - 1, f + 1)); e.preventDefault(); }
    if (e.key === "ArrowLeft") { setFrame((f) => Math.max(0, f - 1)); e.preventDefault(); }
    if (!readOnly && (e.key === "z" && (e.metaKey || e.ctrlKey))) { undo(); e.preventDefault(); }
  };
  const undo = () => {
    const last = [...items].reverse().find((i) => i.frame === frame);
    if (last) persist(items.filter((i) => i.id !== last.id));
  };
  const send = async (e: React.FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t) return;
    const temp: Comment = { id: `tmp-${uid()}`, frame, text: t, author: "You", created_at: new Date().toISOString() };
    setComments((c) => [...c, temp]);  // optimistic
    setText("");
    try { const c = await addComment(aid, frame, t); setComments((cs) => cs.map((x) => (x.id === temp.id ? c : x))); }
    catch (err) { setComments((cs) => cs.filter((x) => x.id !== temp.id)); setText(t); flash(toApiError(err).message); }
  };
  const drop = async (c: Comment) => {
    const prev = comments;
    setComments(comments.filter((x) => x.id !== c.id));
    try { await deleteComment(aid, c.id); } catch (err) { setComments(prev); flash(toApiError(err).message); }
  };

  const draw = (a: Pick<Annotation, "kind" | "points" | "color" | "text">, key: string, ghost = false) => {
    const sw = ghost ? 0.004 : 0.005;
    const P = a.points.map(([x, y]) => [x, y / aspect] as P);  // y scaled so the viewBox keeps real proportions
    const common = { stroke: a.color, strokeWidth: sw, fill: "none", strokeLinecap: "round" as const, strokeLinejoin: "round" as const, opacity: ghost ? 0.7 : 1 };
    if (a.kind === "line" && P.length >= 2) return <line key={key} x1={P[0][0]} y1={P[0][1]} x2={P[1][0]} y2={P[1][1]} {...common} />;
    if (a.kind === "circle" && P.length >= 2) return <circle key={key} cx={P[0][0]} cy={P[0][1]} r={Math.hypot(P[1][0] - P[0][0], P[1][1] - P[0][1])} {...common} />;
    if (a.kind === "freehand") return <polyline key={key} points={P.map((p) => p.join(",")).join(" ")} {...common} />;
    if (a.kind === "text" && P[0]) return (
      <text key={key} x={P[0][0]} y={P[0][1]} fill={a.color} fontSize={0.035} fontWeight={700} stroke="#000" strokeWidth={0.003} paintOrder="stroke">{a.text}</text>);
    if (a.kind === "angle") {
      const deg = P.length === 3 ? angleAt(P[0], P[1], P[2]) : null;
      return (
        <g key={key}>
          <polyline points={P.map((p) => p.join(",")).join(" ")} {...common} />
          {P.map((p, i) => <circle key={i} cx={p[0]} cy={p[1]} r={0.007} fill={a.color} />)}
          {deg != null && <text x={P[1][0] + 0.015} y={P[1][1] - 0.015} fill={a.color} fontSize={0.035} fontWeight={700} stroke="#000" strokeWidth={0.003} paintOrder="stroke">{Math.round(deg)}°</text>}
        </g>
      );
    }
    return null;
  };

  const frameComments = comments.filter((c) => c.frame === frame);
  return (
    <section className="card col" style={{ gap: 12 }} aria-label={readOnly ? "Drawings and comments" : "Annotate and comment"} onKeyDown={onKey}>
      <div className="spread">
        <div><b>{readOnly ? "Coach's notes" : "Annotate & comment"}</b>
          {!readOnly && <span className="xs mu"> · {saved === "saving" ? "Saving…" : saved === "error" ? "Not saved" : "Saved"}</span>}</div>
        {!readOnly && (
          <div className="row" style={{ gap: 4 }} role="toolbar" aria-label="Drawing tools">
            {TOOLS.map((t) => (
              <button key={t.id} className="btn sm ghost" aria-pressed={tool === t.id} title={t.hint} aria-label={t.label}
                onClick={() => { setTool(t.id); setDraft(null); }} style={tool === t.id ? { background: "var(--s3)" } : undefined}>
                <Icon name={t.icon} size={16} /><span className="hide-sm">{t.label}</span>
              </button>
            ))}
            {COLORS.map((c) => (
              <button key={c} aria-label={`Colour ${c}`} aria-pressed={color === c} onClick={() => setColor(c)}
                style={{ width: 22, height: 22, borderRadius: 99, background: c, border: color === c ? "2px solid var(--tx)" : "1px solid var(--line2)" }} />
            ))}
            <button className="btn sm ghost" onClick={undo} aria-label="Undo last drawing on this frame" disabled={!here.length}><Icon name="undo" size={16} /></button>
          </div>
        )}
      </div>
      <div className="grid">
        <div className="span-8 col" style={{ gap: 8 }}>
          <div style={{ position: "relative", width: "100%", aspectRatio: `${aspect}`, background: "#000", borderRadius: 10, overflow: "hidden" }}>
            {q ? <img src={frameUrl(aid, frame, q)} alt={`Frame ${frame}`} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" }} draggable={false} />
              : <div className="skel" style={{ position: "absolute", inset: 0 }} />}
            <svg ref={svg} viewBox={`0 0 1 ${1 / aspect}`} preserveAspectRatio="none" role="img"
              aria-label={`${here.length} drawings on frame ${frame}`}
              style={{ position: "absolute", inset: 0, width: "100%", height: "100%", cursor: readOnly ? "default" : "crosshair", touchAction: readOnly ? "auto" : "none" }}
              onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
              {here.map((a) => draw(a, a.id))}
              {draft && draw({ kind: tool, points: draft, color, text: null }, "draft", true)}
            </svg>
          </div>
          <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
            <button className="btn sm ghost" onClick={() => setFrame((f) => Math.max(0, f - 1))} aria-label="Previous frame"><Icon name="prev" size={16} /></button>
            <input type="range" min={0} max={Math.max(0, frames - 1)} value={frame} onChange={(e) => setFrame(Number(e.target.value))} aria-label="Frame" style={{ flex: 1 }} />
            <button className="btn sm ghost" onClick={() => setFrame((f) => Math.min(frames - 1, f + 1))} aria-label="Next frame"><Icon name="next" size={16} /></button>
            <span className="mono xs" style={{ minWidth: 56, textAlign: "right" }}>F {frame}</span>
          </div>
          <div className="row" style={{ gap: 6 }}>
            {marks.map((m) => <button key={m.label} className="btn sm" aria-pressed={frame === m.frame} onClick={() => setFrame(m.frame)}>{m.label}</button>)}
            {[...marked].filter((f) => !marks.some((m) => m.frame === f)).sort((a, b) => a - b).slice(0, 8).map((f) => (
              <button key={f} className="btn sm ghost" onClick={() => setFrame(f)} aria-label={`Go to annotated frame ${f}`}><Icon name="msg" size={14} />F {f}</button>
            ))}
          </div>
        </div>
        <div className="span-4 col" style={{ gap: 8 }}>
          <span className="label">Comments{comments.length ? ` · ${comments.length}` : ""}</span>
          {!loaded && <div className="skel" style={{ height: 60 }} />}
          {loaded && !comments.length && <p className="small mu">{readOnly ? "No comments." : "Pin a comment to this frame for your coach or for later."}</p>}
          <ul className="col" style={{ gap: 6, listStyle: "none", margin: 0, padding: 0, maxHeight: 320, overflowY: "auto" }}>
            {[...comments].sort((a, b) => a.frame - b.frame).map((c) => (
              <li key={c.id} className="col" style={{ gap: 2, padding: 8, borderRadius: 10, border: `1px solid ${c.frame === frame ? "var(--gtx)" : "var(--line)"}` }}>
                <div className="spread" style={{ flexWrap: "nowrap" }}>
                  <button className="xs mono" onClick={() => setFrame(c.frame)} style={{ background: "none", border: 0, padding: 0, color: "var(--gtx)" }}>F {c.frame}</button>
                  {!readOnly && <button className="btn sm ghost" onClick={() => drop(c)} aria-label="Delete comment" style={{ padding: 2 }}><Icon name="x" size={14} /></button>}
                </div>
                <span className="small">{c.text}</span>
              </li>
            ))}
          </ul>
          {!readOnly && (
            <form onSubmit={send} className="col" style={{ gap: 6 }}>
              <label className="xs mu" htmlFor={`cm-${aid}`}>Comment on frame {frame}{frameComments.length ? ` (${frameComments.length} here)` : ""}</label>
              <textarea id={`cm-${aid}`} className="input" rows={2} maxLength={1000} value={text} onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) void send(e); }} />
              <button className="btn sm primary" disabled={!text.trim()} style={{ alignSelf: "flex-end" }}><Icon name="msg" size={14} />Pin comment</button>
            </form>
          )}
        </div>
      </div>
    </section>
  );
}

function angleAt(a: P, v: P, b: P): number {
  const t = Math.atan2(a[1] - v[1], a[0] - v[0]) - Math.atan2(b[1] - v[1], b[0] - v[0]);
  let d = Math.abs((t * 180) / Math.PI);
  if (d > 180) d = 360 - d;
  return d;
}

/** Keep every point that moved noticeably, capped so a long stroke stays small. */
function simplify(p: P[]): P[] {
  const out: P[] = [p[0]];
  for (const q of p.slice(1)) if (Math.hypot(q[0] - out[out.length - 1][0], q[1] - out[out.length - 1][1]) > 0.004) out.push(q);
  return out.slice(0, 200);
}
