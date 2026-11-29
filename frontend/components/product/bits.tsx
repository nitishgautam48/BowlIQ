"use client";
/* Small shared pieces of the session screens. */

export const prettyDate = (iso: string) =>
  new Date(`${iso}T12:00:00`).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });

export function StatusChip({ s }: { s: string }) {
  const m: Record<string, [string, string]> = { ready: ["g", "Analysed"], processing: ["a", "Analysing"], review: ["a", "Needs review"],
    failed: ["r", "Failed"], empty: ["", "No video yet"] };
  const [c, t] = m[s] ?? ["", s];
  return <span className={`chip ${c}`}>{t}</span>;
}

/** Status dot colour for a ball: green on target, amber 1–2 metrics off, red 3+. */
export function ballDot(outside: number): string {
  return outside === 0 ? "var(--gtx)" : outside <= 2 ? "var(--atx)" : "var(--rtx)";
}

export const today = () => {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
};
