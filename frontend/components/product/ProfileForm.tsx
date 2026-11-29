"use client";
/* Bowler profile fields (onboarding step 1 and Settings → Profile). */
import type { BowlingType, Level, Profile } from "@/lib/product";

export type ProfileDraft = { name: string; height_cm: string; bowling_arm: "right" | "left" | null; bowling_type: BowlingType | null; level: Level | null };

export const toDraft = (p: Profile | null): ProfileDraft => ({
  name: p?.name && p.name !== "Me" ? p.name : "", height_cm: p?.height_cm ? String(p.height_cm) : "",
  bowling_arm: p?.bowling_arm ?? null, bowling_type: p?.bowling_type ?? null, level: p?.level ?? null,
});

export function heightError(h: string): string | null {
  if (!h.trim()) return null;
  const v = Number(h);
  return Number.isFinite(v) && v >= 120 && v <= 230 ? null : "Enter your height in centimetres (120–230).";
}

function Choice<T extends string>({ label, value, opts, onChange }: { label: string; value: T | null; opts: [T, string][]; onChange: (v: T) => void }) {
  return (
    <fieldset className="field" style={{ border: 0, padding: 0, margin: 0 }}>
      <legend className="label" style={{ marginBottom: 6 }}>{label}</legend>
      <div className="seg" role="group" aria-label={label} style={{ flexWrap: "wrap" }}>
        {opts.map(([v, l]) => <button key={v} type="button" aria-pressed={value === v} onClick={() => onChange(v)}>{l}</button>)}
      </div>
    </fieldset>
  );
}

export function ProfileForm({ draft, set }: { draft: ProfileDraft; set: (d: ProfileDraft) => void }) {
  const herr = heightError(draft.height_cm);
  return (
    <div className="col" style={{ gap: 18 }}>
      <div className="field">
        <label className="label" htmlFor="pf-name">Name</label>
        <input id="pf-name" className="input" value={draft.name} maxLength={60} autoComplete="given-name" placeholder="e.g. Sam"
          onChange={(e) => set({ ...draft, name: e.target.value })} />
      </div>
      <div className="field">
        <label className="label" htmlFor="pf-h">Height (cm)</label>
        <input id="pf-h" className="input" inputMode="decimal" value={draft.height_cm} placeholder="e.g. 182" aria-invalid={!!herr}
          aria-describedby="pf-h-hint" onChange={(e) => set({ ...draft, height_cm: e.target.value.replace(/[^\d.]/g, "") })} style={{ maxWidth: 180 }} />
        <span id="pf-h-hint" className={herr ? "hint r" : "hint"}>{herr ?? "Turns stride length and ball speed into real distances."}</span>
      </div>
      <Choice label="Bowling arm" value={draft.bowling_arm} opts={[["right", "Right"], ["left", "Left"]]} onChange={(v) => set({ ...draft, bowling_arm: v })} />
      <Choice label="Bowling type" value={draft.bowling_type} opts={[["fast", "Fast"], ["fast-medium", "Fast-medium"], ["medium", "Medium"], ["spin", "Spin"]]}
        onChange={(v) => set({ ...draft, bowling_type: v })} />
      <Choice label="Level" value={draft.level} opts={[["junior", "Junior"], ["club", "Club"], ["academy", "Academy"], ["first-class", "First-class"], ["international", "International"]]}
        onChange={(v) => set({ ...draft, level: v })} />
    </div>
  );
}

export const GOALS: { id: string; title: string; body: string }[] = [
  { id: "pace", title: "Bowl faster", body: "Fixes ranked by what research links to ball speed: run-up, front-leg brace, trunk." },
  { id: "accuracy", title: "Hit my areas", body: "A repeatable release point and line: consistency of release first." },
  { id: "consistency", title: "Repeat my action", body: "Ball-to-ball repeatability and fewer one-off technique breakdowns." },
  { id: "injury-free", title: "Stay injury-free", body: "Load patterns (mixed action, counter-rotation, workload spikes) first." },
];
