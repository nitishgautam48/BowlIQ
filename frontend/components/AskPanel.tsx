"use client";
/* Ask your analysis: a side panel chat over the user's own data. Answers cite the session / delivery they come from,
   use only stored numbers (checked on the server) and say "I don't have data for that" when the data isn't there. */
import Link from "next/link";
import { useEffect, useRef, useState } from "react";
import { Icon } from "@/components/Icons";
import { toApiError } from "@/lib/api";
import { useAsk } from "@/lib/askContext";
import { type AskAnswer, ask, createPlan, getDashboard, getPlan } from "@/lib/product";

interface Msg { role: "user" | "assistant"; text: string; answer?: AskAnswer; error?: string; link?: { href: string; label: string };
  replace?: string }

/** "build my 2 week plan", "make me a plan", "create training plan" (typos like "buold" included): an action, done
 *  directly instead of being sent to the language model. */
function wantsPlan(q: string): boolean {
  const t = q.toLowerCase();
  return /\bplan\b/.test(t) && /(\bb\w{0,3}ld|make|creat|generat|start|new|give|want|need|set ?up|prepare)/.test(t)
    && !/\b(how|what|why|when|which|did|does|is)\b.*\bplan\b.*\?/.test(t);
}
const SUGGEST = ["What should I work on first?", "How has my ball speed changed?", "Did my front knee improve since last session?",
  "Which ball was my best and why?"];

function citeHref(id: string): string | null {
  const [kind, v] = id.split(":");
  if (kind === "session") return `/sessions/${v}`;
  if (kind === "delivery") return `/results/${v}`;
  return null;
}

export function AskPanel() {
  const { open, setOpen, page } = useAsk();
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => { if (open) setTimeout(() => input.current?.focus(), 50); }, [open]);
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [msgs, busy]);
  useEffect(() => {
    if (!open) return;
    const k = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [open, setOpen]);
  const buildPlan = async (sessionId: string | null, replace: boolean) => {
    setBusy(true);
    try {
      if (!replace) {
        const cur = await getPlan();
        if (cur) {
          setMsgs((m) => [...m, { role: "assistant", text: `You already have a 2-week plan (${cur.progress.done} of ${cur.progress.total} done, ` +
            `${cur.progress.days_left} days left), working on ${cur.fixes.map((f) => f.title.toLowerCase()).join(", ")}.`,
            link: { href: "/plan", label: "Open my plan" }, replace: sessionId ?? "latest" }]);
          return;
        }
      }
      let sid = sessionId && sessionId !== "latest" ? sessionId : null;
      if (!sid) sid = (await getDashboard()).focus?.session_id ?? null;
      if (!sid) {
        setMsgs((m) => [...m, { role: "assistant", text: "A plan is built from an analysed session's top fixes, and you don't have one yet. " +
          "Film a nets session first.", link: { href: "/capture", label: "Start a session" } }]);
        return;
      }
      const p = await createPlan(sid);
      setMsgs((m) => [...m, { role: "assistant", text: `Done: your 2-week plan starts today and works on ${p.fixes.map((f) => f.title.toLowerCase()).join(", ")}, ` +
        `with drills from the coaching notes, rest days and a re-test on day 14.`, link: { href: "/plan", label: "Open my plan" } }]);
    } catch (e) {
      setMsgs((m) => [...m, { role: "assistant", text: "", error: toApiError(e).message }]);
    } finally {
      setBusy(false);
    }
  };
  const send = async (text: string) => {
    const question = text.trim();
    if (question.length < 2 || busy) return;
    if (wantsPlan(question)) {
      setMsgs((m) => [...m, { role: "user", text: question }]);
      setQ("");
      await buildPlan(page.session_id ?? null, false);
      return;
    }
    const history = msgs.filter((m) => !m.error).map((m) => ({ role: m.role, text: m.text })).slice(-8);
    setMsgs((m) => [...m, { role: "user", text: question }]);
    setQ("");
    setBusy(true);
    try {
      const a = await ask(question, history, { session_id: page.session_id, analysis_id: page.analysis_id });
      setMsgs((m) => [...m, { role: "assistant", text: a.answer, answer: a }]);
    } catch (e) {
      setMsgs((m) => [...m, { role: "assistant", text: "", error: toApiError(e).message }]);
    } finally {
      setBusy(false);
    }
  };
  if (!open) return null;
  return (
    <aside className="askpanel" role="dialog" aria-modal="false" aria-label="Ask your analysis">
      <div className="spread" style={{ padding: "14px 16px", borderBottom: "1px solid var(--line)" }}>
        <div className="row" style={{ gap: 8 }}>
          <Icon name="spark" color="var(--gtx)" />
          <b>Ask your analysis</b>
        </div>
        <button className="btn sm ghost" onClick={() => setOpen(false)} aria-label="Close Ask"><Icon name="x" /></button>
      </div>
      <div className="col" style={{ flex: 1, overflowY: "auto", padding: 16, gap: 12 }} aria-live="polite">
        {page.label && <span className="chip" style={{ alignSelf: "flex-start" }}>Looking at: {page.label}</span>}
        {msgs.length === 0 && (
          <div className="col" style={{ gap: 10 }}>
            <p className="small mu">Answers come only from your own sessions, deliveries and the coaching notes, with the source of each
              number. If BowlIQ hasn&apos;t measured it, it says so.</p>
            {SUGGEST.map((s) => (
              <button key={s} className="btn sm" style={{ justifyContent: "flex-start", textAlign: "left" }} onClick={() => send(s)}>{s}</button>
            ))}
          </div>
        )}
        {msgs.map((m, i) => (
          <div key={i} className={m.role === "user" ? "bubble me" : "bubble"}>
            {m.error ? <span className="r small">{m.error}</span> : <p style={{ whiteSpace: "pre-wrap" }}>{m.text}</p>}
            {(m.link || m.replace) && (
              <div className="row" style={{ gap: 6, marginTop: 8 }}>
                {m.link && <Link href={m.link.href} className="btn sm primary" onClick={() => setOpen(false)}>{m.link.label}</Link>}
                {m.replace && <button className="btn sm" disabled={busy} onClick={() => buildPlan(m.replace ?? null, true)}>Replace it with a new plan</button>}
              </div>
            )}
            {m.answer && m.answer.citations.length > 0 && (
              <div className="row" style={{ gap: 6, marginTop: 8 }}>
                <span className="xs mu">From</span>
                {m.answer.citations.map((c) => {
                  const href = citeHref(c.id);
                  return href ? (
                    <Link key={c.id} href={href} className="chip g" onClick={() => setOpen(false)}>{c.label}</Link>
                  ) : <span key={c.id} className="chip">{c.label}</span>;
                })}
              </div>
            )}
            {m.answer && !m.answer.available && <p className="xs a" style={{ marginTop: 6 }}>Assistant offline</p>}
          </div>
        ))}
        {busy && <div className="bubble" aria-label="Thinking"><span className="dots"><i /><i /><i /></span></div>}
        <div ref={end} />
      </div>
      <form className="row" style={{ padding: 12, borderTop: "1px solid var(--line)", flexWrap: "nowrap", alignItems: "flex-end" }}
        onSubmit={(e) => { e.preventDefault(); void send(q); }}>
        <label htmlFor="ask-q" className="sr-only">Your question</label>
        <textarea id="ask-q" ref={input} className="input" rows={2} maxLength={500} placeholder="Ask about your sessions…" value={q}
          onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void send(q); } }}
          style={{ resize: "none" }} />
        <button className="btn primary" type="submit" disabled={busy || q.trim().length < 2} aria-label="Send">Send</button>
      </form>
    </aside>
  );
}
