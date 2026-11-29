"use client";
/* One session: finding deliveries → review filmstrip → per-ball analysis progress (results stream in) → report. */
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { ErrorBox, SkeletonBlocks } from "@/components/Common";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { ShareDialog } from "@/components/product/ShareDialog";
import { StatusChip, prettyDate } from "@/components/product/bits";
import { Report } from "@/components/session/Report";
import { Review } from "@/components/session/Review";
import { type ApiError, toApiError } from "@/lib/api";
import { useAskPage } from "@/lib/askContext";
import { analyseSession, type DeliveryRow, type Progress, type SessionSummary, type SessionRow, createPlan, deleteSession, getProgress, getSession, getSessionLinks, getSummary,
  sessionPdfUrl } from "@/lib/product";
import { useLinksMap } from "@/lib/useMediaLinks";

export default function SessionPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const flash = useToast();
  const [p, setP] = useState<Progress | null>(null);
  const [sm, setSm] = useState<SessionSummary | null>(null);
  const [row, setRow] = useState<SessionRow | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [q, setQ] = useState<string | null>(null);
  const [share, setShare] = useState(false);
  const [confirmDel, setConfirmDel] = useState(false);
  const [planBusy, setPlanBusy] = useState(false);
  const [confirmRedo, setConfirmRedo] = useState(false);
  const status = useRef<string | null>(null);
  useAskPage({ session_id: id });

  const load = useCallback(async () => {
    try {
      const x = await getProgress(id);
      setP(x);
      setErr(null);
      if (status.current !== x.status) setRow(await getSession(id));
      if (x.status === "ready" && status.current !== "ready") setSm(await getSummary(id));
      status.current = x.status;
    } catch (e) { setErr(toApiError(e)); }
  }, [id]);
  useEffect(() => { void load(); }, [load]);
  useEffect(() => {  // poll while something is running
    if (!p || (p.status !== "processing" && !p.deliveries.some((d) => d.status === "analysing" || d.status === "pending" && p.job?.status === "running"))) return;
    const t = setInterval(() => void load(), 2000);
    return () => clearInterval(t);
  }, [p, load]);
  useEffect(() => {
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const get = () => getSessionLinks(id).then((l) => {
      if (!alive) return;
      setQ(l.query);
      timer = setTimeout(get, Math.max(60_000, (l.expires_at - 300) * 1000 - Date.now()));
    }).catch(() => {});
    void get();
    return () => { alive = false; clearTimeout(timer); };
  }, [id]);
  const fixAids = (sm?.fixes ?? []).slice(0, 3).flatMap((f) => [f.best_ball?.analysis_id, f.worst_ball?.analysis_id]).filter((x): x is string => !!x);
  const links = useLinksMap(fixAids);

  const buildPlan = async () => {
    setPlanBusy(true);
    try { await createPlan(id); flash("Your 2-week plan is ready"); router.push("/plan"); }
    catch (e) { flash(toApiError(e).message); } finally { setPlanBusy(false); }
  };
  const remove = async () => {
    setConfirmDel(false);
    try { await deleteSession(id); flash("Session deleted"); router.push("/sessions"); } catch (e) { flash(toApiError(e).message); }
  };
  const redo = async () => {
    setConfirmRedo(false);
    try { const r = await analyseSession(id, true); flash(`Re-analysing ${r.deliveries} balls`); setSm(null); status.current = null; void load(); }
    catch (e) { flash(toApiError(e).message); }
  };
  const reload = () => { status.current = null; void load(); };

  const finding = p?.status === "processing" && (/finding|starting|queued|checking/i.test(p.job?.stage ?? "queued") || !p.deliveries.length)
    && p.deliveries.every((d) => d.status === "detected");
  const analysing = p?.status === "processing" && !finding;
  const title = sm ? "Session report" : p?.status === "review" ? "Check deliveries" : "Session";

  return (
    <AppShell title={title} actions={
      <div className="row" style={{ gap: 6 }}>
        {p && <span className="hide-sm"><StatusChip s={p.status} /></span>}
        <button className="btn sm ghost" onClick={() => setConfirmDel(true)} aria-label="Delete session"><Icon name="trash" size={16} /></button>
      </div>}>
      <p className="xs mu" style={{ marginBottom: 12 }}><Link href="/sessions">Sessions</Link> / {row ? `${prettyDate(row.date)} · ${row.type === "match" ? "Match" : "Nets"}` : "…"}</p>
      {err && <ErrorBox error={err} onRetry={reload} />}
      {!p && !err && <SkeletonBlocks blocks={[[12, 110], [12, 180], [6, 260], [6, 260]]} />}
      {p?.status === "empty" && (
        <div className="card col" style={{ gap: 10 }}>
          <b>No video in this session yet</b>
          <Link href="/capture" className="btn primary" style={{ alignSelf: "flex-start" }}>Add a video</Link>
        </div>
      )}
      {p?.status === "failed" && (
        <ErrorBox title="This session couldn't be processed" error={{ message: p.message ?? p.job?.error_message ?? "Processing failed.", fix: "Check the filming guide and upload the video again.", code: p.job?.error_code ?? undefined }} />
      )}
      {finding && (
        <div className="card col" style={{ gap: 10 }} role="status" aria-live="polite">
          <div className="spread"><b>Finding deliveries…</b><span className="mono">{Math.round(p?.job?.progress ?? 0)}%</span></div>
          <div className="bar"><div style={{ width: `${Math.round(p?.job?.progress ?? 0)}%` }} /></div>
          <p className="small mu">BowlIQ is scanning the video for each release. You&apos;ll check what it found before anything is analysed.</p>
        </div>
      )}
      {p?.status === "review" && row && <Review s={row} deliveries={p.deliveries} q={q} reload={reload}
        setDeliveries={(d) => setP({ ...p, deliveries: d })} />}
      {analysing && p && <Analysing deliveries={p.deliveries} />}
      {p?.status === "ready" && !sm && <SkeletonBlocks blocks={[[12, 110], [4, 120], [4, 120], [4, 120], [12, 120]]} />}
      {p?.status === "ready" && sm && (
        <Report sm={sm} links={links} ballHref={(aid) => `/results/${aid}?session=${id}`} actions={<>
          <button className="btn sm" onClick={() => setShare(true)}><Icon name="share" size={16} />Share</button>
          <button className="btn sm" onClick={() => setConfirmRedo(true)}><Icon name="undo" size={16} />Re-analyse</button>
          {q && <a className="btn sm" href={sessionPdfUrl(id, q)} target="_blank" rel="noopener"><Icon name="dl" size={16} />PDF</a>}
          {sm.fixes.length > 0 && <button className="btn sm primary" onClick={buildPlan} disabled={planBusy}><Icon name="check" size={16} />{planBusy ? "Building…" : "Build 2-week plan"}</button>}
        </>} />
      )}
      {share && <ShareDialog kind="session" id={id} onClose={() => setShare(false)} />}
      {confirmRedo && <ConfirmDialog title="Re-analyse every ball?" body="Each ball is analysed again from the original video with the current version of BowlIQ. Drawings and comments on the old analyses are replaced." confirmLabel="Re-analyse"
        onConfirm={redo} onCancel={() => setConfirmRedo(false)} />}
      {confirmDel && <ConfirmDialog title="Delete this session?" body="The video, every delivery and its analysis are deleted. This can't be undone." confirmLabel="Delete" danger
        onConfirm={remove} onCancel={() => setConfirmDel(false)} />}
    </AppShell>
  );
}

function Analysing({ deliveries }: { deliveries: DeliveryRow[] }) {
  const done = deliveries.filter((d) => d.status === "done").length;
  const total = deliveries.length;
  return (
    <section className="col" style={{ gap: 12 }} aria-label="Analysis progress">
      <div className="card col" style={{ gap: 8 }} role="status" aria-live="polite">
        <div className="spread"><b>Analysing {total} {total === 1 ? "ball" : "balls"}</b><span className="mono">{done} / {total}</span></div>
        <div className="bar"><div style={{ width: `${(100 * done) / Math.max(1, total)}%` }} /></div>
        <p className="small mu">Each ball takes about a minute. Open any finished ball now; the session report appears when all are done.</p>
      </div>
      <ul className="col" style={{ gap: 8, listStyle: "none", margin: 0, padding: 0 }}>
        {deliveries.map((d) => (
          <li key={d.id} className="card spread" style={{ padding: "10px 14px" }}>
            <div className="row" style={{ gap: 10 }}>
              <b className="mono">#{d.number}</b>
              {d.status === "done" ? <span className="small g">{d.ball_speed_kmh != null ? `${Math.round(d.ball_speed_kmh)} km/h` : "Done"}</span>
                : d.status === "failed" ? <span className="small r" title={d.error_message ?? undefined}>{d.error_message ?? "Failed"}</span>
                : d.status === "analysing" ? <span className="small mu">{d.stage ?? "Analysing"}…</span> : <span className="small mu">Waiting</span>}
            </div>
            {d.status === "analysing" && <div className="bar" style={{ width: 120 }}><div style={{ width: `${d.progress}%` }} /></div>}
            {d.status === "done" && d.analysis_id && <Link href={`/results/${d.analysis_id}`} className="btn sm ghost">Open →</Link>}
          </li>
        ))}
      </ul>
    </section>
  );
}
