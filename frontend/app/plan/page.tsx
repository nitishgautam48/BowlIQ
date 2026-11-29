"use client";
/* Training plan: 14 days of drills from the top fixes, a daily checklist, the re-test day and the before/after. */
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { ConfirmDialog } from "@/components/ConfirmDialog";
import { Empty, ErrorBox, SkeletonBlocks } from "@/components/Common";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { prettyDate } from "@/components/product/bits";
import { type ApiError, toApiError } from "@/lib/api";
import { fmtVal } from "@/lib/format";
import { type Plan, archivePlan, checkPlanItem, getPlan } from "@/lib/product";

export default function PlanPage() {
  const flash = useToast();
  const [plan, setPlan] = useState<Plan | null | undefined>(undefined);
  const [err, setErr] = useState<ApiError | null>(null);
  const [confirm, setConfirm] = useState(false);
  const load = useCallback(() => { setErr(null); getPlan().then(setPlan).catch((e) => setErr(toApiError(e))); }, []);
  useEffect(load, [load]);

  const toggle = async (itemId: string, done: boolean) => {
    if (!plan) return;
    const prev = plan;
    setPlan({ ...plan, progress: { ...plan.progress, done: plan.progress.done + (done ? 1 : -1) },
      days: plan.days.map((d) => ({ ...d, items: d.items.map((i) => (i.id === itemId ? { ...i, done } : i)) })) });
    try { await checkPlanItem(plan.id, itemId, done); } catch (e) { setPlan(prev); flash(`Couldn't save: ${toApiError(e).message}`); }
  };
  const end = async () => {
    setConfirm(false);
    if (!plan) return;
    try { await archivePlan(plan.id); flash("Plan ended"); setPlan(null); } catch (e) { flash(toApiError(e).message); }
  };

  return (
    <AppShell title="Training plan" actions={plan ? <button className="btn sm ghost" onClick={() => setConfirm(true)}>End plan</button> : undefined}>
      {err && <ErrorBox error={err} onRetry={load} />}
      {plan === undefined && !err && <SkeletonBlocks blocks={[[12, 120], [12, 300]]} />}
      {plan === null && (
        <Empty title="No training plan yet" body="Open an analysed session and press “Build 2-week plan”: BowlIQ turns its top fixes into daily drills from the coaching notes, with a re-test at the end.">
          <Link href="/sessions" className="btn primary">Choose a session</Link>
        </Empty>
      )}
      {plan && (
        <div className="col" style={{ gap: 16 }}>
          <section className="card col" style={{ gap: 12 }}>
            <div className="spread">
              <div className="col" style={{ gap: 4 }}>
                <span className="label">{prettyDate(plan.start_date)} – {prettyDate(plan.end_date)}</span>
                <h2 style={{ fontSize: 22 }}>Working on {plan.fixes.map((f) => f.title.toLowerCase()).join(", ")}</h2>
                <p className="small mu">Built from your <Link href={`/sessions/${plan.source_session_id}`}>session on {prettyDate(plan.days[0]?.date ?? plan.start_date)}</Link>.</p>
              </div>
              <div className="stat" style={{ textAlign: "right" }}><span className="v">{plan.progress.done}/{plan.progress.total}</span><span className="k">done · {plan.progress.days_left} days left</span></div>
            </div>
            <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={plan.progress.total} aria-valuenow={plan.progress.done} aria-label="Plan progress">
              <div style={{ width: `${(100 * plan.progress.done) / Math.max(1, plan.progress.total)}%` }} /></div>
            <div className="row" style={{ gap: 8 }}>
              {plan.fixes.map((f) => <span key={f.metric} className="chip">{f.title}: {fmtVal(f.baseline, f.unit)}{f.target_text ? ` → ${f.target_text}` : ""}</span>)}
            </div>
          </section>

          {plan.retest_due && !plan.retest && (
            <div className="warnbox spread">
              <span className="small"><b>Re-test day.</b> Film a session with the same camera set-up; the before/after appears here automatically once it&apos;s analysed.</span>
              <Link href="/capture" className="btn sm primary"><Icon name="cam" size={16} />Film re-test</Link>
            </div>
          )}
          {plan.retest && (
            <section className="card col" style={{ gap: 10 }} aria-label="Before and after">
              <div className="spread"><span className="label">Before / after</span>
                <span className="small"><b className="g">{plan.retest.improved} of {plan.retest.measured}</b> fixes improved · <Link href={`/sessions/${plan.retest.session_id}`}>re-test {prettyDate(plan.retest.date)}</Link></span></div>
              <div className="grid">
                {plan.retest.changes.map((c) => (
                  <div key={c.metric} className="span-4 col" style={{ gap: 4, border: "1px solid var(--line)", borderRadius: 12, padding: 12 }}>
                    <span className="small">{c.name}</span>
                    <span className="mono"><span className="mu">{fmtVal(c.before, c.unit)}</span> → <b>{fmtVal(c.after, c.unit)}</b></span>
                    <span className={`xs ${c.better === true ? "g" : c.better === false ? "r" : "mu"}`}>{c.better === true ? "Better" : c.better === false ? "Worse" : "No target"} ({c.change > 0 ? "+" : ""}{Math.round(c.change * 10) / 10} {c.unit})</span>
                  </div>
                ))}
              </div>
            </section>
          )}

          <section aria-label="Daily checklist" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill,minmax(250px,1fr))", gap: 12 }}>
            {plan.days.map((d) => {
              const isToday = plan.progress.today === d.day;
              const allDone = d.items.length > 0 && d.items.every((i) => i.done);
              return (
                <article key={d.day} className="card col" aria-current={isToday ? "date" : undefined}
                  style={{ gap: 6, borderColor: isToday ? "var(--gtx)" : undefined, opacity: d.kind === "rest" ? 0.8 : 1 }}>
                  <div className="spread">
                    <b className="small">Day {d.day} · {prettyDate(d.date)}</b>
                    {isToday ? <span className="chip g">Today</span> : allDone ? <Icon name="ok" size={16} color="var(--gtx)" /> : d.kind !== "bowl" && <span className="chip">{d.kind === "rest" ? "Rest" : "Re-test"}</span>}
                  </div>
                  {d.items.map((i) => (
                    <label key={i.id} className={i.done ? "check done" : "check"}>
                      <input type="checkbox" checked={i.done} onChange={(e) => toggle(i.id, e.target.checked)} />
                      <span className="small">{i.title ? <b>{i.title}: </b> : null}{i.text}</span>
                    </label>
                  ))}
                </article>
              );
            })}
          </section>
        </div>
      )}
      {confirm && <ConfirmDialog title="End this plan?" body="Your ticks are kept with the plan, but it leaves your home screen. You can build a new one from any session." confirmLabel="End plan"
        onConfirm={end} onCancel={() => setConfirm(false)} />}
    </AppShell>
  );
}
