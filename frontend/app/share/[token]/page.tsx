"use client";
/* Public, read-only view of a shared session or delivery. No sign-in; media links are signed for exactly what was shared. */
import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import { Logo } from "@/components/AppShell";
import { ConfPip, ErrorBox, SkeletonBlocks } from "@/components/Common";
import { Annotate } from "@/components/delivery/Annotate";
import { Report } from "@/components/session/Report";
import { type ApiError, toApiError, videoUrl } from "@/lib/api";
import { STATUS_TEXT, fmtDate, fmtVal } from "@/lib/format";
import { type Annotation, type Comment, type SessionRow, type SessionSummary, type Summary, openShare } from "@/lib/product";
import type { AnalysisResult } from "@/types/analysis";

type Shared =
  | { kind: "delivery"; result: AnalysisResult; media: Record<string, string>; annotations: Annotation[]; comments: Comment[] }
  | { kind: "session"; session: SessionRow; summary: Summary; media: Record<string, string> };

export default function SharePage() {
  const { token } = useParams<{ token: string }>();
  const [data, setData] = useState<Shared | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  useEffect(() => { openShare(token).then((d) => setData(d as unknown as Shared)).catch((e) => setErr(toApiError(e))); }, [token]);
  return (
    <div style={{ minHeight: "100vh" }}>
      <header className="mk-top"><Logo /><span className="chip">Shared · read-only</span></header>
      <main id="main" className="mk" style={{ width: "100%", maxWidth: 1180, paddingBottom: 48 }}>
        {err && <ErrorBox error={err} title="This link doesn't work" />}
        {!data && !err && <SkeletonBlocks blocks={[[12, 110], [8, 320], [4, 320]]} />}
        {data?.kind === "session" && (
          <Report sm={{ ...data.summary, session: data.session, vs_previous: null } as SessionSummary} links={data.media} ballHref={() => null} />
        )}
        {data?.kind === "delivery" && <SharedDelivery d={data} />}
        <p className="xs mu" style={{ marginTop: 32 }}>Measured from video with <Link href="/">BowlIQ</Link>. Numbers carry the confidence shown next to them.</p>
      </main>
    </div>
  );
}

function SharedDelivery({ d }: { d: Extract<Shared, { kind: "delivery" }> }) {
  const r = d.result;
  const q = d.media[r.id] ?? null;
  const bs = r.ball_speed;
  return (
    <div className="col" style={{ gap: 16 }}>
      <section className="card grid" style={{ gap: 20 }}>
        <div className="span-8 col" style={{ gap: 6 }}>
          <span className="small mu">{fmtDate(r.created_at)} · {r.bowling_arm}-arm</span>
          <h1 style={{ fontSize: "clamp(22px,3vw,30px)" }}>{r.report.headline_insight}</h1>
          <p className="mu">{r.report.headline_sub}</p>
        </div>
        <div className="span-4 col" style={{ gap: 4 }}>
          <span className="label">Ball speed</span>
          {bs.value_kmh != null ? <span className="mono" style={{ fontSize: 40, fontWeight: 600 }}>{Math.round(bs.value_kmh)} <span className="small mu">km/h</span></span>
            : <span className="mu">Not measured</span>}
        </div>
      </section>
      {q && (
        <video src={videoUrl(r.id, q)} controls playsInline preload="metadata" aria-label="Annotated delivery video"
          style={{ width: "100%", maxHeight: "70vh", borderRadius: 14, background: "#000" }} />
      )}
      {r.findings.length > 0 && (
        <section className="col" style={{ gap: 10 }} aria-label="Top fixes">
          <h2 style={{ fontSize: 20 }}>Top fixes</h2>
          {r.findings.map((f) => (
            <article key={f.rank} className="card col" style={{ gap: 4 }}>
              <span className="label">Fix {f.rank}</span><b>{f.title}</b>
              <p className="small mu">{fmtVal(f.measured, f.unit)}{f.target_text ? ` · target ${f.target_text}` : ""}</p>
            </article>
          ))}
        </section>
      )}
      <section className="col" style={{ gap: 10 }} aria-label="Key numbers">
        <h2 style={{ fontSize: 20 }}>Key numbers</h2>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill,minmax(180px,1fr))", gap: 10 }}>
          {r.metrics.filter((m) => m.value != null && m.status !== "not_measured").map((m) => (
            <div key={m.key} className="card col" style={{ gap: 4, padding: 14 }}>
              <span className="xs mu">{m.name}</span>
              <span className="mono" style={{ fontSize: 22, fontWeight: 600 }}>{fmtVal(m.value, m.unit)}</span>
              <span className="row xs" style={{ gap: 6 }}><ConfPip level={m.confidence} reason={m.confidence_reason} label={false} tip={false} />{STATUS_TEXT[m.status]}</span>
            </div>
          ))}
        </div>
      </section>
      {(d.annotations.length > 0 || d.comments.length > 0) && (
        <Annotate aid={r.id} q={q} frames={r.video.frame_count} aspect={r.video.width / Math.max(1, r.video.height)} readOnly
          initial={{ annotations: d.annotations, comments: d.comments }}
          marks={[{ label: "Back foot", frame: r.events.bfc.frame }, { label: "Front foot", frame: r.events.ffc.frame }, { label: "Release", frame: r.events.release.frame }]} />
      )}
      <p className="small mu">{r.report.limits_note}</p>
    </div>
  );
}
