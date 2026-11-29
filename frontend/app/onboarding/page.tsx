"use client";
/* First visit: profile → goal → how to film → first upload. Skippable; everything is editable later in Settings. */
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Logo } from "@/components/AppShell";
import { ErrorBox } from "@/components/Common";
import { FilmingGuide } from "@/components/product/FilmingGuide";
import { GOALS, ProfileForm, type ProfileDraft, heightError, toDraft } from "@/components/product/ProfileForm";
import { useToast } from "@/components/Toast";
import { type ApiError, getToken, toApiError } from "@/lib/api";
import { markOnboarded } from "@/lib/onboarding";
import { getProfile, putProfile } from "@/lib/product";

const STEPS = ["Your profile", "Your goal", "How to film", "First session"];

export default function Onboarding() {
  const router = useRouter();
  const flash = useToast();
  const [step, setStep] = useState(0);
  const [draft, setDraft] = useState<ProfileDraft>(toDraft(null));
  const [goal, setGoal] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [err, setErr] = useState<ApiError | null>(null);
  useEffect(() => {
    if (!getToken()) { router.replace("/login?next=/onboarding"); return; }
    getProfile().then((p) => { setDraft(toDraft(p)); setGoal(p.goal); }).catch(() => {});
  }, [router]);
  const save = async (): Promise<boolean> => {
    setErr(null);
    setSaving(true);
    try {
      await putProfile({ name: draft.name.trim() || "Me", height_cm: draft.height_cm ? Number(draft.height_cm) : null,
        bowling_arm: draft.bowling_arm, bowling_type: draft.bowling_type, level: draft.level, goal });
      return true;
    } catch (e) {
      setErr(toApiError(e));
      return false;
    } finally {
      setSaving(false);
    }
  };
  const next = async () => {
    if (step === 0 && heightError(draft.height_cm)) return;
    if (step <= 1 && !(await save())) return;
    setStep((s) => Math.min(STEPS.length - 1, s + 1));
  };
  const skip = () => { markOnboarded("skipped"); flash("You can finish your profile any time in Settings."); router.push("/home"); };
  const finish = (to: string) => { markOnboarded("done"); router.push(to); };
  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column" }}>
      <header className="mk-top"><Logo /><button className="btn ghost sm" onClick={skip}>Skip for now</button></header>
      <main className="mk" style={{ width: "100%", maxWidth: 720, paddingBottom: 48 }}>
        <div className="col" style={{ gap: 20 }}>
          <div className="col" style={{ gap: 8 }}>
            <div className="steps" aria-hidden="true">{STEPS.map((s, i) => <span key={s} data-on={i <= step} />)}</div>
            <p className="xs mu">Step {step + 1} of {STEPS.length} · {STEPS[step]}</p>
          </div>
          <div className="card col" style={{ gap: 20 }}>
            {step === 0 && (
              <>
                <div><h1 style={{ fontSize: 26 }}>Welcome to BowlIQ</h1><p className="mu" style={{ marginTop: 6 }}>A few details make every number fit you: your height turns pixels into metres, your arm and level set the context.</p></div>
                <ProfileForm draft={draft} set={setDraft} />
              </>
            )}
            {step === 1 && (
              <>
                <div><h1 style={{ fontSize: 26 }}>What do you want most?</h1><p className="mu" style={{ marginTop: 6 }}>Your goal decides which fix BowlIQ puts first on your home screen and in your training plan.</p></div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(220px,1fr))", gap: 10 }} role="group" aria-label="Goal">
                  {GOALS.map((g) => (
                    <button key={g.id} type="button" className="opt" aria-pressed={goal === g.id} onClick={() => setGoal(g.id)}>
                      <b>{g.title}</b><span className="small mu">{g.body}</span>
                    </button>
                  ))}
                </div>
              </>
            )}
            {step === 2 && (
              <>
                <div><h1 style={{ fontSize: 26 }}>How to film a session</h1><p className="mu" style={{ marginTop: 6 }}>One camera on a tripod is enough. Film the whole nets session: BowlIQ finds each delivery for you.</p></div>
                <FilmingGuide />
              </>
            )}
            {step === 3 && (
              <>
                <div><h1 style={{ fontSize: 26 }}>Your first session</h1><p className="mu" style={{ marginTop: 6 }}>Record with this device&apos;s camera, or upload a nets video (up to 10 minutes) or a few clips.</p></div>
                <div className="row" style={{ gap: 10 }}>
                  <button className="btn primary lg" onClick={() => finish("/capture?tab=record")}>Record now</button>
                  <button className="btn lg" onClick={() => finish("/capture?tab=upload")}>Upload a video</button>
                </div>
                <p className="small mu">No footage yet? <Link href="/home" onClick={() => markOnboarded("done")}>Go to your home screen</Link> and come back after your next nets session.</p>
              </>
            )}
            {err && <ErrorBox error={err} />}
            {step < 3 && (
              <div className="spread">
                <button className="btn ghost" onClick={() => setStep((s) => Math.max(0, s - 1))} disabled={step === 0}>Back</button>
                <button className="btn primary" onClick={next} disabled={saving || (step === 0 && !!heightError(draft.height_cm))}>
                  {saving ? "Saving…" : "Continue"}
                </button>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
