"use client";
/* Settings → Profile & goal (the same fields as onboarding), plus a way to see the filming guide again. */
import Link from "next/link";
import { useEffect, useState } from "react";
import { GOALS, ProfileForm, type ProfileDraft, heightError, toDraft } from "@/components/product/ProfileForm";
import { useToast } from "@/components/Toast";
import { toApiError } from "@/lib/api";
import { getProfile, putProfile } from "@/lib/product";

export function ProfileSettings() {
  const flash = useToast();
  const [draft, setDraft] = useState<ProfileDraft | null>(null);
  const [goal, setGoal] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  useEffect(() => { getProfile().then((p) => { setDraft(toDraft(p)); setGoal(p.goal); }).catch(() => setDraft(toDraft(null))); }, []);
  if (!draft) return <div className="card"><div className="skel" style={{ height: 200 }} /></div>;
  const save = async () => {
    setSaving(true);
    try {
      await putProfile({ name: draft.name.trim() || "Me", height_cm: draft.height_cm ? Number(draft.height_cm) : null,
        bowling_arm: draft.bowling_arm, bowling_type: draft.bowling_type, level: draft.level, goal });
      flash("Profile saved");
    } catch (e) { flash(toApiError(e).message); } finally { setSaving(false); }
  };
  return (
    <section className="card col" style={{ gap: 18 }} aria-labelledby="pf-title">
      <div className="spread"><h2 id="pf-title" style={{ fontSize: 18 }}>Profile &amp; goal</h2><Link href="/onboarding" className="small">Run the welcome steps again</Link></div>
      <ProfileForm draft={draft} set={setDraft} />
      <fieldset style={{ border: 0, padding: 0, margin: 0 }}>
        <legend className="label" style={{ marginBottom: 6 }}>Goal</legend>
        <div className="seg" role="group" aria-label="Goal" style={{ flexWrap: "wrap" }}>
          {GOALS.map((g) => <button key={g.id} type="button" aria-pressed={goal === g.id} onClick={() => setGoal(g.id)}>{g.title}</button>)}
        </div>
      </fieldset>
      <div><button className="btn primary" onClick={save} disabled={saving || !!heightError(draft.height_cm)}>{saving ? "Saving…" : "Save profile"}</button></div>
    </section>
  );
}
