"use client";
/* Session report: header, three "session story" cards, ball-by-ball strip, charts, top fixes with best vs worst ball.
   Used by the owner's session page and (read-only) by the public share page. */
import Link from "next/link";
import { useMemo, useState } from "react";
import { BallLine, KinSeqCurves, PhaseBar, ReleaseScatter } from "@/components/charts";
import { Icon } from "@/components/Icons";
import { ballDot, prettyDate } from "@/components/product/bits";
import { frameUrl } from "@/lib/api";
import { fmtVal } from "@/lib/format";
import type { Fix, SessionSummary } from "@/lib/product";

const r1 = (v: number) => Math.round(v * 10) / 10;

export function Report({ sm, links, ballHref, actions }: {
  sm: SessionSummary; links: Record<string, string>; ballHref: (aid: string) => string | null; actions?: React.ReactNode;
}) {
  const s = sm.session;
  const balls = sm.per_ball;
  // ball speed when it was tracked on any ball; otherwise the top fix's metric (so the strip and chart show numbers)
  const hasSpeed = balls.some((b) => b.ball_speed_kmh != null);
  const primary = hasSpeed ? null : (sm.fixes.find((f) => balls.some((b) => b.metrics[f.metric]?.value != null)) ?? null);
  const [metric, setMetric] = useState<string>(hasSpeed || !primary ? "ball_speed" : primary.metric);
  const metricKeys = useMemo(() => Object.keys(sm.metrics).filter((k) => balls.some((b) => b.metrics[k]?.value != null)), [sm.metrics, balls]);
  const series = metric === "ball_speed" ? balls.map((b) => b.ball_speed_kmh) : balls.map((b) => b.metrics[metric]?.value ?? null);
  const fixFor = sm.fixes.find((f) => f.metric === metric);
  const fat = metric === "ball_speed" ? null : sm.fatigue.metrics[metric];
  const score = sm.consistency.score?.score;
  const story = stories(sm);

  return (
    <div className="col" style={{ gap: 16 }}>
      <section className="card spread" aria-label="Session summary" style={{ alignItems: "flex-start" }}>
        <div className="col" style={{ gap: 10 }}>
          <div className="row" style={{ gap: 8 }}>
            <h2 style={{ fontSize: 24 }}>{prettyDate(s.date)} · {s.type === "match" ? "Match" : "Nets"}</h2>
            {sm.action_type && <span className={`chip ${sm.action_type.low_confidence ? "" : "g"}`} title={`${Math.round(sm.action_type.share * 100)} % of ${sm.action_type.deliveries} balls`}>
              {sm.action_type.type} action</span>}
          </div>
          <div className="row" style={{ gap: 28 }}>
            <div className="stat"><span className="v">{sm.deliveries}</span><span className="k">balls</span></div>
            <div className="stat"><span className="v">{sm.ball_speed ? <>{Math.round(sm.ball_speed.median)}<span className="small mu"> ± {r1(sm.ball_speed.iqr / 2)}</span></> : "–"}</span>
              <span className="k">median km/h ± half IQR</span></div>
            <div className="stat"><span className="v">{score != null ? Math.round(score) : "–"}</span><span className="k">consistency /100</span></div>
            {sm.kinematic_sequence && <div className="stat"><span className="v">{Math.round(sm.kinematic_sequence.median_score)}</span><span className="k">sequence /100</span></div>}
          </div>
        </div>
        {actions && <div className="row" style={{ gap: 8 }}>{actions}</div>}
      </section>

      {!sm.ready && <div className="warnbox small">{sm.reason ?? "Too few balls were analysed for session statistics; per-ball results are below."}</div>}

      <section className="grid" aria-label="Session story">
        {story.map((c) => (
          <article key={c.title} className="card span-4 col" style={{ gap: 6 }}>
            <span className="label" style={{ color: c.tone }}>{c.label}</span>
            <h3 style={{ fontSize: 17 }}>{c.title}</h3>
            <p className="small mu">{c.body}</p>
          </article>
        ))}
      </section>

      {balls.length > 0 && (
        <section className="card col" style={{ gap: 10 }} aria-label="Ball by ball">
          <div className="spread"><span className="label">Ball by ball · {hasSpeed ? "km/h" : primary ? `${primary.title.toLowerCase()} (${primary.unit})` : "km/h"}</span>
            <span className="xs mu row" style={{ gap: 10 }}>
              <span className="row" style={{ gap: 4 }}><span className="dot" style={{ background: "var(--gtx)" }} />on target</span>
              <span className="row" style={{ gap: 4 }}><span className="dot" style={{ background: "var(--atx)" }} />1–2 off</span>
              <span className="row" style={{ gap: 4 }}><span className="dot" style={{ background: "var(--rtx)" }} />3+ off</span></span></div>
          <ol className="strip" tabIndex={0} aria-label="Balls in order" style={{ listStyle: "none", margin: 0, padding: "0 0 6px" }}>
            {balls.map((b) => {
              const href = ballHref(b.analysis_id);
              const body = (
                <>
                  <span className="row xs" style={{ gap: 6 }}><span className="dot" style={{ background: ballDot(b.outside) }} />#{b.number}</span>
                  <b className="mono">{b.ball_speed_kmh != null ? `${Math.round(b.ball_speed_kmh)}` : primary && b.metrics[primary.metric]?.value != null
                    ? `${Math.round(b.metrics[primary.metric].value)}${primary.unit === "°" ? "°" : ""}` : "–"}</b>
                  <span className="xs mu">{b.outside ? `${b.outside} off target` : "all on target"}</span>
                </>
              );
              return <li key={b.delivery}>{href ? <Link href={href} className="ball" aria-label={`Ball ${b.number}: ${b.ball_speed_kmh != null ? `${Math.round(b.ball_speed_kmh)} km/h, ` : ""}${b.outside} metrics off target`}>{body}</Link> : <div className="ball">{body}</div>}</li>;
            })}
          </ol>
        </section>
      )}

      <section className="grid" aria-label="Charts">
        <div className="card span-6 col" style={{ gap: 10 }}>
          <div className="spread"><span className="label">By ball</span>
            <select className="input" aria-label="Metric to plot" value={metric} onChange={(e) => setMetric(e.target.value)} style={{ width: "auto", padding: "4px 8px" }}>
              <option value="ball_speed">Ball speed</option>
              {metricKeys.map((k) => <option key={k} value={k}>{sm.metrics[k].name}</option>)}
            </select></div>
          {series.some((v) => v != null) ? (
            <BallLine balls={balls.map((b) => b.number)} values={series} unit={metric === "ball_speed" ? "km/h" : sm.metrics[metric]?.unit ?? ""}
              name={metric === "ball_speed" ? "Ball speed" : sm.metrics[metric]?.name ?? metric}
              target={fixFor ? [fixFor.target_min, fixFor.target_max] : undefined}
              trend={fat ? { slope: fat.slope_per_ball, flagged: fat.flagged } : null} />
          ) : <p className="small mu">Not measured on any ball.</p>}
          {fat?.flagged && <p className="xs r">Drifted {fat.direction} across the session ({r1(fat.change_first_to_last)} first to last).</p>}
        </div>
        <div className="card span-6 col" style={{ gap: 10 }}>
          <span className="label">Release point</span>
          {sm.consistency.release_point ? (
            <ReleaseScatter points={sm.consistency.release_point.points} mean={sm.consistency.release_point.mean} ellipse={sm.consistency.release_point.ellipse_95} />
          ) : <p className="small mu">Release point needs at least three balls with the hand and front foot in view.</p>}
        </div>
        {sm.kinematic_sequence && (
          <div className="card span-12 col" style={{ gap: 10 }}>
            <div className="spread"><span className="label">Kinematic sequence (session median)</span>
              <span className="xs mu">Order {sm.kinematic_sequence.typical_order.join(" → ")} in {Math.round(sm.kinematic_sequence.typical_order_share * 100)} % of balls</span></div>
            <KinSeqCurves curves={sm.kinematic_sequence.curves ?? {}} peaks={sm.kinematic_sequence.peak_ms_from_ffc} />
          </div>
        )}
        {sm.phases && (
          <div className="card span-12 col" style={{ gap: 10 }}>
            <span className="label">Phase timing</span>
            <PhaseBar phases={sm.phases} />
          </div>
        )}
      </section>

      <section className="col" style={{ gap: 12 }} aria-label="Top fixes">
        <h2 style={{ fontSize: 20 }}>Top fixes</h2>
        {sm.fixes.length === 0 && <p className="small mu">Nothing is consistently off target this session.</p>}
        {sm.fixes.slice(0, 3).map((f) => <FixCard key={f.metric} f={f} links={links} ballHref={ballHref} />)}
        {sm.strengths.length > 0 && (
          <div className="card col" style={{ gap: 6 }}>
            <span className="label">Strengths</span>
            {sm.strengths.slice(0, 4).map((x) => <p key={x.metric} className="small"><Icon name="ok" size={15} color="var(--gtx)" /> {x.text}</p>)}
          </div>
        )}
      </section>

      {sm.vs_previous && sm.vs_previous.changes.some((c) => Math.abs(c.change) > 1e-9) && (
        <section className="card col" style={{ gap: 10 }} aria-label="Compared with the previous session">
          <span className="label">Since {prettyDate(sm.vs_previous.date)}</span>
          <div style={{ overflowX: "auto" }}>
            <table className="small" style={{ width: "100%", borderCollapse: "collapse" }}>
              <thead><tr className="xs mu" style={{ textAlign: "left" }}><th scope="col">Metric</th><th scope="col">Before</th><th scope="col">Now</th><th scope="col">Change</th></tr></thead>
              <tbody>
                {sm.vs_previous.changes.filter((c) => Math.abs(c.change) > 1e-9).map((c) => (
                  <tr key={c.metric} style={{ borderTop: "1px solid var(--line)" }}>
                    <td style={{ padding: "6px 0" }}>{c.name}</td><td className="mono">{fmtVal(c.before, c.unit)}</td><td className="mono">{fmtVal(c.after, c.unit)}</td>
                    <td className={`mono ${c.better === true ? "g" : c.better === false ? "r" : ""}`}>{c.change > 0 ? "+" : ""}{r1(c.change)} {c.unit}{c.better === true ? " ✓" : ""}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

function FixCard({ f, links, ballHref }: { f: Fix; links: Record<string, string>; ballHref: (aid: string) => string | null }) {
  return (
    <article className="card col" style={{ gap: 12 }}>
      <div className="spread" style={{ alignItems: "flex-start" }}>
        <div className="col" style={{ gap: 4 }}>
          <span className="label">Fix {f.rank}</span>
          <h3 style={{ fontSize: 18 }}>{f.title}</h3>
          <p className="small mu">Session median <b className="mono" style={{ color: "var(--tx)" }}>{fmtVal(f.measured, f.unit)}</b>
            {f.target_text ? <> · target {f.target_text}</> : null} · outside it in {f.balls_outside} of {f.balls_measured} balls ({f.pattern})</p>
        </div>
        {f.confidence && <span className="chip">{f.confidence} confidence</span>}
      </div>
      {(f.best_ball || f.worst_ball) && (
        <div className="grid">
          {([["Best ball", f.best_ball, "g"], ["Worst ball", f.worst_ball, "r"]] as const).map(([label, e, tone]) => e && (
            <figure key={label} className="span-6 col" style={{ gap: 6, margin: 0 }}>
              <div style={{ borderRadius: 10, overflow: "hidden", background: "#000", aspectRatio: "16 / 9" }}>
                {e.frame != null && links[e.analysis_id] ? (
                  <img src={frameUrl(e.analysis_id, e.frame, links[e.analysis_id], null, e.view != null && e.view !== "side-on" && e.view !== "3d")}
                    alt={`${label}: ball ${e.number}, ${fmtVal(e.value, f.unit)}`} loading="lazy" style={{ width: "100%", height: "100%", objectFit: "contain" }} />
                ) : <div className="skel" style={{ width: "100%", height: "100%" }} />}
              </div>
              <figcaption className="xs row" style={{ gap: 6 }}>
                <b className={tone}>{label}</b> · ball {e.number} · <span className="mono">{fmtVal(e.value, f.unit)}</span>
                {ballHref(e.analysis_id) && <Link href={ballHref(e.analysis_id) as string}>open →</Link>}
              </figcaption>
            </figure>
          ))}
        </div>
      )}
    </article>
  );
}

function stories(sm: SessionSummary): { label: string; title: string; body: string; tone: string }[] {
  const out: { label: string; title: string; body: string; tone: string }[] = [];
  const f = sm.fixes[0];
  out.push(f ? { label: "Biggest fix", tone: "var(--atx)", title: f.title,
    body: `Median ${fmtVal(f.measured, f.unit)}${f.target_text ? ` against ${f.target_text}` : ""}, outside the target on ${f.balls_outside} of ${f.balls_measured} balls.` }
    : { label: "Biggest fix", tone: "var(--gtx)", title: "Nothing stands out", body: "No metric was consistently outside its target this session." });
  const vp = sm.vs_previous;
  const up = vp?.changes.filter((c) => c.better === true).sort((a, b) => Math.abs(b.change) - Math.abs(a.change))[0];
  if (vp && up) out.push({ label: "Improved since last session", tone: "var(--gtx)", title: up.name,
    body: `${fmtVal(up.before, up.unit)} → ${fmtVal(up.after, up.unit)} since ${prettyDate(vp.date)}.${vp.ball_speed ? ` Ball speed ${vp.ball_speed.change >= 0 ? "+" : ""}${r1(vp.ball_speed.change)} km/h.` : ""}` });
  else if (vp) out.push({ label: "Since last session", tone: "var(--mu)", title: "No clear improvement yet",
    body: `Compared with ${prettyDate(vp.date)}, no tracked metric moved clearly in the right direction.` });
  else out.push({ label: "Since last session", tone: "var(--mu)", title: "Your baseline", body: "This is your first analysed session: the next one will be compared with it." });
  const fl = sm.fatigue.flags[0];
  const sc = sm.consistency.score?.score;
  if (fl) out.push({ label: "Fatigue", tone: "var(--rtx)", title: `${fl.name} drifted`, body: fl.text });
  else if (sm.fatigue.ball_speed?.flagged) out.push({ label: "Fatigue", tone: "var(--rtx)", title: "Pace dropped",
    body: `Ball speed went ${sm.fatigue.ball_speed.direction} by ${Math.abs(r1(sm.fatigue.ball_speed.change_first_to_last))} km/h from first to last ball.` });
  else if (sm.consistency.anomalies.length) {
    const a = sm.consistency.anomalies[0];
    out.push({ label: "Consistency", tone: "var(--atx)", title: `Ball ${a.number} was the odd one out`,
      body: `${a.metrics.length} ${a.metrics.length === 1 ? "metric was" : "metrics were"} far from your session average${sc != null ? `; overall consistency ${Math.round(sc)}/100` : ""}.` });
  } else out.push({ label: "Consistency", tone: "var(--gtx)", title: sc != null ? `${Math.round(sc)}/100 consistency` : "No fatigue signs",
    body: "No metric drifted across the session and no ball stood out as an outlier." });
  return out;
}
