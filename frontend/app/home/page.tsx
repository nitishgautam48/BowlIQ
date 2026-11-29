"use client";
/* Home: greeting + the current focus fix, Start session, the latest session, trends, the plan, this week's workload. */
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ErrorBox, SkeletonBlocks } from "@/components/Common";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { Sparkline } from "@/components/charts";
import { FilmingGuide } from "@/components/product/FilmingGuide";
import { StatusChip, prettyDate } from "@/components/product/bits";
import { type ApiError, toApiError } from "@/lib/api";
import { fmtVal } from "@/lib/format";
import { onboardingState } from "@/lib/onboarding";
import { type Dashboard, checkPlanItem, createPlan, getDashboard } from "@/lib/product";

function greeting(): string {
  const h = new Date().getHours();
  return h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
}

export default function Home() {
  const router = useRouter();
  const flash = useToast();
  const [d, setD] = useState<Dashboard | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [busyPlan, setBusyPlan] = useState(false);
  const load = useCallback(() => {
    setErr(null);
    getDashboard().then((x) => {
      if (!x.onboarded && x.sessions === 0 && !onboardingState()) { router.replace("/onboarding"); return; }
      setD(x);
    }).catch((e) => setErr(toApiError(e)));
  }, [router]);
  useEffect(load, [load]);

  const toggle = async (itemId: string, done: boolean) => {
    if (!d?.plan?.today) return;
    const prev = d;
    const patch = (x: Dashboard): Dashboard => x.plan && x.plan.today ? { ...x, plan: { ...x.plan,
      progress: { ...x.plan.progress, done: x.plan.progress.done + (done ? 1 : -1) },
      today: { ...x.plan.today, items: x.plan.today.items.map((i) => (i.id === itemId ? { ...i, done } : i)) } } } : x;
    setD(patch(d));  // optimistic
    try { await checkPlanItem(d.plan.id, itemId, done); } catch (e) { setD(prev); flash(`Couldn't save: ${toApiError(e).message}`); }
  };
  const buildPlan = async () => {
    if (!d?.focus) return;
    setBusyPlan(true);
    try { await createPlan(d.focus.session_id); flash("Your 2-week plan is ready"); router.push("/plan"); }
    catch (e) { flash(toApiError(e).message); } finally { setBusyPlan(false); }
  };

  const name = d?.profile.name && d.profile.name !== "Me" ? `, ${d.profile.name}` : "";
  return (
    <AppShell title="Home" actions={<Link href="/capture" className="btn sm primary" aria-label="Start session"><Icon name="cam" size={16} /><span className="hide-sm">Start session</span></Link>}>
      {err && <ErrorBox error={err} onRetry={load} />}
      {!d && !err && <SkeletonBlocks blocks={[[12, 120], [8, 220], [4, 220], [4, 140], [4, 140], [4, 140]]} />}
      {d && (
        <div className="col" style={{ gap: 16 }}>
          <section className="card" style={{ background: "linear-gradient(135deg, color-mix(in srgb, var(--accent) 10%, var(--s1)), var(--s1))" }}>
            <div className="spread" style={{ alignItems: "flex-start" }}>
              <div className="col" style={{ gap: 8, flex: "1 1 360px" }}>
                <p className="small mu">{greeting()}{name}.</p>
                {d.focus ? (
                  <>
                    <span className="label">Your focus</span>
                    <h2 style={{ fontSize: 26 }}>{d.focus.title}</h2>
                    <p className="mu">
                      Median <b className="mono" style={{ color: "var(--tx)" }}>{fmtVal(d.focus.measured, d.focus.unit)}</b>
                      {d.focus.target_text && <> against a target of {d.focus.target_text}</>}
                      {d.focus.balls_measured ? <> · outside it in {d.focus.balls_outside} of {d.focus.balls_measured} balls</> : null}
                      {" "}on <Link href={`/sessions/${d.focus.session_id}`}>{prettyDate(d.focus.session_date)}</Link>.
                    </p>
                    {d.focus.cue && <p><b>Cue:</b> {d.focus.cue}</p>}
                    {d.focus.drill && <p className="small mu"><b style={{ color: "var(--tx)" }}>Drill:</b> {d.focus.drill}</p>}
                  </>
                ) : (
                  <>
                    <h2 style={{ fontSize: 26 }}>Film a nets session to find your focus</h2>
                    <p className="mu">Record or upload one session: BowlIQ finds every delivery, measures each one and picks the fix that matters most across the session.</p>
                  </>
                )}
              </div>
              <div className="col" style={{ gap: 8, alignItems: "stretch", minWidth: 200 }}>
                <Link href="/capture" className="btn primary lg"><Icon name="cam" />Start session</Link>
                {d.focus && !d.plan && <button className="btn" onClick={buildPlan} disabled={busyPlan}>{busyPlan ? "Building…" : "Build a 2-week plan"}</button>}
              </div>
            </div>
          </section>

          {d.sessions === 0 ? (
            <section className="card col" style={{ gap: 12 }}>
              <h2 style={{ fontSize: 18 }}>Before your first session</h2>
              <FilmingGuide compact />
              <div className="row"><Link href="/capture?tab=record" className="btn primary">Record now</Link><Link href="/capture?tab=upload" className="btn">Upload a video</Link></div>
            </section>
          ) : (
            <div className="grid">
              {d.latest_session && (
                <Link href={`/sessions/${d.latest_session.id}`} className="card span-6 col" style={{ gap: 12, color: "var(--tx)" }}>
                  <div className="spread"><span className="label">Latest session</span><StatusChip s={d.latest_session.status} /></div>
                  <h3 style={{ fontSize: 20 }}>{prettyDate(d.latest_session.date)} · {d.latest_session.type === "match" ? "Match" : "Nets"}</h3>
                  <div className="row" style={{ gap: 24 }}>
                    <div className="stat"><span className="v">{d.latest_session.deliveries}</span><span className="k">balls</span></div>
                    <div className="stat"><span className="v">{d.latest_session.ball_speed ? Math.round(d.latest_session.ball_speed.median) : "–"}</span><span className="k">median km/h</span></div>
                    <div className="stat"><span className="v">{d.latest_session.consistency ?? "–"}</span><span className="k">consistency</span></div>
                    {d.latest_session.action_type && <span className="chip">{d.latest_session.action_type}</span>}
                  </div>
                  <span className="small g">{d.latest_session.status === "review" ? "Check the deliveries →" : d.latest_session.status === "ready" ? "Open session report →" : "Open session →"}</span>
                </Link>
              )}
              <section className="card span-6 col" style={{ gap: 12 }} aria-label="Trends">
                <span className="label">Trends · last {d.trends.points.length} sessions</span>
                <Trend label="Ball speed" unit="km/h" values={d.trends.points.map((p) => p.ball_speed)} />
                {d.trends.metric && <Trend label={d.trends.metric_name ?? "Focus metric"} unit={d.trends.unit ?? ""} values={d.trends.points.map((p) => p.focus_metric)} />}
                <Trend label="Consistency" unit="/100" values={d.trends.points.map((p) => p.consistency)} />
              </section>
              <section className="card span-6 col" style={{ gap: 10 }} aria-label="Training plan">
                <div className="spread"><span className="label">Training plan</span>{d.plan && <Link href="/plan" className="small">Open plan →</Link>}</div>
                {d.plan ? (
                  <>
                    <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={d.plan.progress.total} aria-valuenow={d.plan.progress.done} aria-label="Plan progress"><div style={{ width: `${(100 * d.plan.progress.done) / Math.max(1, d.plan.progress.total)}%` }} /></div>
                    <p className="xs mu">{d.plan.progress.done} of {d.plan.progress.total} done · {d.plan.progress.days_left} days left</p>
                    {d.plan.retest_due && <div className="warnbox small"><b>Re-test day.</b> Film a session with the same set-up to see your before/after.</div>}
                    {d.plan.retest && <p className="small">Re-test on {prettyDate(d.plan.retest.date)}: <b className="g">{d.plan.retest.improved} of {d.plan.retest.measured}</b> fixes improved. <Link href="/plan">See the comparison</Link></p>}
                    {d.plan.today ? (
                      <div>
                        <p className="small" style={{ marginBottom: 4 }}><b>Today · day {d.plan.today.day}</b></p>
                        {d.plan.today.items.map((i) => (
                          <label key={i.id} className={i.done ? "check done" : "check"}>
                            <input type="checkbox" checked={i.done} onChange={(e) => toggle(i.id, e.target.checked)} />
                            <span className="small">{i.text}</span>
                          </label>
                        ))}
                      </div>
                    ) : <p className="small mu">No plan day today.</p>}
                  </>
                ) : d.focus ? (
                  <><p className="small mu">Turn your top fixes into 14 days of drills, with a re-test at the end.</p>
                    <div><button className="btn sm primary" onClick={buildPlan} disabled={busyPlan}>Build my plan</button></div></>
                ) : <p className="small mu">A plan is built from an analysed session.</p>}
              </section>
              <section className="card span-6 col" style={{ gap: 10 }} aria-label="Workload this week">
                <span className="label">Workload this week</span>
                <div className="row" style={{ gap: 24 }}>
                  <div className="stat"><span className="v">{d.workload.this_week}</span><span className="k">balls this week</span></div>
                  <div className="stat"><span className="v">{d.workload.chronic_4wk_mean}</span><span className="k">4-week weekly average</span></div>
                  <div className="stat"><span className="v">{d.workload.acwr ?? "–"}</span><span className="k">acute : chronic</span></div>
                </div>
                {d.workload.flags.map((f) => <p key={f} className="warnbox small">{f}</p>)}
                {!d.workload.flags.length && <p className="small mu">Steady load. Spikes above 1.5× your 4-week average are flagged here.</p>}
              </section>
            </div>
          )}
        </div>
      )}
    </AppShell>
  );
}

function Trend({ label, unit, values }: { label: string; unit: string; values: (number | null)[] }) {
  const last = [...values].reverse().find((v) => v != null);
  return (
    <div className="spread" style={{ flexWrap: "nowrap" }}>
      <div><div className="small">{label}</div><div className="mono" style={{ fontSize: 18, fontWeight: 600 }}>{last != null ? `${Math.round(last * 10) / 10} ${unit}` : "–"}</div></div>
      <Sparkline values={values} label={`${label} over recent sessions`} />
    </div>
  );
}
