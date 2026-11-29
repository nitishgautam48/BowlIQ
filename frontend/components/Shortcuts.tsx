"use client";
/* Global keyboard shortcuts (g h / g c / g s / g p navigation, / opens Ask, ? shows this list). Pages add their own
   (the delivery view: space, ← →, 1–4). Ignored while typing in a field. */
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { useAsk } from "@/lib/askContext";

export const SHORTCUTS: [string, string][] = [
  ["g h", "Home"], ["g c", "Capture"], ["g s", "Sessions"], ["g p", "Training plan"], ["/", "Ask your analysis"], ["?", "This list"],
  ["s", "Share (delivery view)"], ["m", "All metrics (delivery view)"], ["Space", "Play / pause (delivery view)"], ["← →", "Previous / next frame"], ["1 – 4", "3D view: side, front, top, behind"],
  ["Esc", "Close a panel or dialog"],
];

export function typing(e: KeyboardEvent): boolean {
  const t = e.target as HTMLElement | null;
  return !!t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable);
}

export function Shortcuts() {
  const router = useRouter();
  const { setOpen } = useAsk();
  const [help, setHelp] = useState(false);
  const g = useRef(0);
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (typing(e) || e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "Escape") { setHelp(false); return; }
      if (e.key === "?") { setHelp((h) => !h); return; }
      if (e.key === "/") { e.preventDefault(); setOpen(true); return; }
      if (e.key === "g") { g.current = Date.now(); return; }
      if (Date.now() - g.current < 1200) {
        const to = { h: "/home", c: "/capture", s: "/sessions", p: "/plan" }[e.key];
        if (to) { g.current = 0; router.push(to); }
      }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [router, setOpen]);
  if (!help) return null;
  return (
    <div className="overlay" onClick={() => setHelp(false)}>
      <div className="dialog" role="dialog" aria-modal="true" aria-labelledby="kbd-title" style={{ maxWidth: 440 }} onClick={(e) => e.stopPropagation()}>
        <div className="spread" style={{ marginBottom: 12 }}>
          <h2 id="kbd-title" style={{ fontSize: 18 }}>Keyboard shortcuts</h2>
          <button className="btn sm ghost" onClick={() => setHelp(false)} aria-label="Close">Close</button>
        </div>
        <table className="t"><tbody>
          {SHORTCUTS.map(([k, d]) => <tr key={k}><td><kbd className="kbd">{k}</kbd></td><td>{d}</td></tr>)}
        </tbody></table>
      </div>
    </div>
  );
}
