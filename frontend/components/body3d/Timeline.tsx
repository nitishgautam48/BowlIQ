"use client";
/* Shared timeline for the 3D view and the 2D video: play/pause, speed 0.1×–1×, frame step, scrubber with the BFC /
   FFC / release markers. Frames are the 3D window's frames. */
export interface Marker { label: string; frame: number; color: string }

export const SPEEDS = [0.1, 0.25, 0.5, 1];

export function Timeline({ frame, frames, fps, playing, speed, markers, onFrame, onPlay, onSpeed }: {
  frame: number; frames: number; fps: number; playing: boolean; speed: number; markers: Marker[];
  onFrame: (f: number) => void; onPlay: (p: boolean) => void; onSpeed: (s: number) => void;
}) {
  const f = Math.round(frame);
  const pct = (x: number) => `${(100 * x) / Math.max(1, frames - 1)}%`;
  const step = (d: number) => { onPlay(false); onFrame(Math.max(0, Math.min(frames - 1, f + d))); };
  return (
    <div className="col" style={{ gap: 8 }}>
      <div style={{ position: "relative", height: 26 }}>
        <input type="range" min={0} max={Math.max(0, frames - 1)} step={1} value={f} aria-label="Frame"
          onChange={(e) => { onPlay(false); onFrame(Number(e.target.value)); }}
          style={{ position: "absolute", inset: "8px 0 auto 0", width: "100%" }} />
        {markers.map((m) => (
          <button key={m.label} onClick={() => { onPlay(false); onFrame(m.frame); }} title={`${m.label} (frame ${m.frame})`}
            aria-label={`Jump to ${m.label}`}
            style={{ position: "absolute", left: pct(m.frame), top: 0, transform: "translateX(-50%)", background: "none",
              border: 0, padding: 0, cursor: "pointer", color: m.color, fontSize: 10, fontWeight: 700, lineHeight: 1 }}>
            ▼<span style={{ display: "block", fontSize: 9 }}>{m.label}</span>
          </button>
        ))}
      </div>
      <div className="row" style={{ gap: 6, flexWrap: "wrap", alignItems: "center" }}>
        <button className="btn sm" onClick={() => step(-1)} aria-label="Previous frame">◀︎ 1</button>
        <button className="btn sm primary" onClick={() => onPlay(!playing)} aria-pressed={playing} style={{ minWidth: 76 }}>
          {playing ? "Pause" : "Play"}
        </button>
        <button className="btn sm" onClick={() => step(1)} aria-label="Next frame">1 ▶︎</button>
        <label className="xs mu row" style={{ gap: 4, alignItems: "center" }}>
          Speed
          <select value={speed} onChange={(e) => onSpeed(Number(e.target.value))} aria-label="Playback speed">
            {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
          </select>
        </label>
        <span className="xs mu mono" style={{ marginLeft: "auto" }}>F {f} / {frames - 1} · {(f / fps).toFixed(3)} s</span>
      </div>
    </div>
  );
}
