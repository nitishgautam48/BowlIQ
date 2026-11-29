"use client";
/* Small SVG charts for the session screens. Each has an accessible name (role="img" + aria-label) summarising what it
   shows, and draws with the design tokens so it works in both themes. */
import { useId } from "react";

const SEG_COLOR: Record<string, string> = { pelvis: "var(--ctx)", trunk: "var(--atx)", shoulders: "#A78BFA", arm: "var(--gtx)" };
const SEG_NAME: Record<string, string> = { pelvis: "Pelvis", trunk: "Trunk", shoulders: "Shoulders", arm: "Bowling arm" };

function ext(v: number[], pad = 0.08): [number, number] {
  const f = v.filter((x) => Number.isFinite(x));
  if (!f.length) return [0, 1];
  let lo = Math.min(...f), hi = Math.max(...f);
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const p = (hi - lo) * pad;
  return [lo - p, hi + p];
}

export function Sparkline({ values, label, width = 120, height = 36, color = "var(--gtx)" }: {
  values: (number | null)[]; label: string; width?: number; height?: number; color?: string;
}) {
  const pts = values.map((v, i) => [i, v] as const).filter(([, v]) => v != null) as [number, number][];
  if (pts.length < 2) return <span className="xs mu">{pts.length ? "1 session so far" : "No data yet"}</span>;
  const [lo, hi] = ext(pts.map((p) => p[1]));
  const x = (i: number) => 2 + (i / Math.max(1, values.length - 1)) * (width - 4);
  const y = (v: number) => height - 3 - ((v - lo) / (hi - lo)) * (height - 6);
  const d = pts.map(([i, v], k) => `${k ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const last = pts[pts.length - 1];
  return (
    <svg width={width} height={height} role="img" aria-label={label} style={{ overflow: "visible" }}>
      <path d={d} fill="none" stroke={color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={x(last[0])} cy={y(last[1])} r={3} fill={color} />
    </svg>
  );
}

function Axes({ w, h, m, xl, yl }: { w: number; h: number; m: { l: number; r: number; t: number; b: number }; xl: string; yl: string }) {
  return (
    <g fontSize={11} fill="var(--mu)">
      <line x1={m.l} y1={h - m.b} x2={w - m.r} y2={h - m.b} stroke="var(--line2)" />
      <line x1={m.l} y1={m.t} x2={m.l} y2={h - m.b} stroke="var(--line2)" />
      <text x={(m.l + w - m.r) / 2} y={h - 4} textAnchor="middle">{xl}</text>
      <text x={12} y={(m.t + h - m.b) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(m.t + h - m.b) / 2})`}>{yl}</text>
    </g>
  );
}

const fmt = (v: number, d = 0) => v.toFixed(d);

/** Release point: release ahead of the front foot (x) vs release height (y), with the 95 % ellipse. */
export function ReleaseScatter({ points, mean, ellipse, onPick, numbers }: {
  points: [number, number][]; mean: [number, number]; ellipse: { axes: [number, number]; angle_deg: number } | null;
  onPick?: (i: number) => void; numbers?: number[];
}) {
  const w = 360, h = 260, m = { l: 44, r: 12, t: 12, b: 34 };
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const [x0, x1] = ext([...xs, mean[0] - (ellipse?.axes[0] ?? 0), mean[0] + (ellipse?.axes[0] ?? 0)], 0.12);
  const [y0, y1] = ext([...ys, mean[1] - (ellipse?.axes[0] ?? 0), mean[1] + (ellipse?.axes[0] ?? 0)], 0.12);
  const X = (v: number) => m.l + ((v - x0) / (x1 - x0)) * (w - m.l - m.r);
  const Y = (v: number) => h - m.b - ((v - y0) / (y1 - y0)) * (h - m.t - m.b);
  const sx = (w - m.l - m.r) / (x1 - x0), sy = (h - m.t - m.b) / (y1 - y0);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img"
      aria-label={`Release point of ${points.length} balls: mean ${fmt(mean[0], 1)} % height ahead of the front foot at ${fmt(mean[1], 1)} % height.`}>
      <Axes w={w} h={h} m={m} xl="Release ahead of front foot (% height)" yl="Release height (% height)" />
      {[y0, (y0 + y1) / 2, y1].map((v) => <text key={v} x={m.l - 6} y={Y(v) + 4} fontSize={10} textAnchor="end" fill="var(--fa)">{fmt(v)}</text>)}
      {[x0, (x0 + x1) / 2, x1].map((v) => <text key={v} x={X(v)} y={h - m.b + 14} fontSize={10} textAnchor="middle" fill="var(--fa)">{fmt(v)}</text>)}
      {ellipse && (
        <ellipse cx={X(mean[0])} cy={Y(mean[1])} rx={Math.max(2, ellipse.axes[0] * sx)} ry={Math.max(2, ellipse.axes[1] * sy)}
          transform={`rotate(${-ellipse.angle_deg} ${X(mean[0])} ${Y(mean[1])})`} fill="color-mix(in srgb, var(--gtx) 10%, transparent)"
          stroke="var(--gtx)" strokeDasharray="4 3" />
      )}
      {points.map((p, i) => (
        <g key={i} style={{ cursor: onPick ? "pointer" : "default" }} onClick={() => onPick?.(i)}>
          <circle cx={X(p[0])} cy={Y(p[1])} r={6} fill="var(--gtx)" fillOpacity={0.85} stroke="var(--s1)" strokeWidth={1.5}>
            <title>{`Ball ${numbers?.[i] ?? i + 1}: ${fmt(p[0], 1)} ahead, ${fmt(p[1], 1)} high`}</title>
          </circle>
        </g>
      ))}
      <circle cx={X(mean[0])} cy={Y(mean[1])} r={3} fill="var(--tx)" />
    </svg>
  );
}

/** One metric (or ball speed) by ball number, with the session trend line when fatigue analysis flagged it. */
export function BallLine({ balls, values, unit, name, target, trend }: {
  balls: number[]; values: (number | null)[]; unit: string; name: string;
  target?: [number | null, number | null]; trend?: { slope: number; flagged: boolean } | null;
}) {
  const w = 360, h = 220, m = { l: 44, r: 12, t: 12, b: 34 };
  const vs = values.filter((v): v is number => v != null);
  const tv = [target?.[0], target?.[1]].filter((v): v is number => v != null);
  const [y0, y1] = ext([...vs, ...tv]);
  const b0 = Math.min(...balls), b1 = Math.max(...balls);
  const X = (b: number) => m.l + ((b - b0) / Math.max(1, b1 - b0)) * (w - m.l - m.r);
  const Y = (v: number) => h - m.b - ((v - y0) / (y1 - y0)) * (h - m.t - m.b);
  const pts = balls.map((b, i) => [b, values[i]] as const).filter(([, v]) => v != null) as [number, number][];
  const id = useId();
  let tl = null;
  if (trend && pts.length >= 2) {
    const mx = pts.reduce((s, p) => s + p[0], 0) / pts.length, my = pts.reduce((s, p) => s + p[1], 0) / pts.length;
    tl = [[b0, my + trend.slope * (b0 - mx)], [b1, my + trend.slope * (b1 - mx)]];
  }
  return (
    <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img"
      aria-label={`${name} by ball (${unit}): from ${vs.length ? fmt(vs[0], 1) : "–"} on the first measured ball to ${vs.length ? fmt(vs[vs.length - 1], 1) : "–"} on the last${trend?.flagged ? ", a significant drift" : ""}.`}>
      <Axes w={w} h={h} m={m} xl="Ball number" yl={unit} />
      {target && target[0] != null && target[1] != null && (
        <rect x={m.l} y={Y(target[1])} width={w - m.l - m.r} height={Math.max(1, Y(target[0]) - Y(target[1]))} fill="color-mix(in srgb, var(--gtx) 9%, transparent)" />
      )}
      {target && target[0] == null && target[1] != null && (
        <line x1={m.l} x2={w - m.r} y1={Y(target[1])} y2={Y(target[1])} stroke="var(--atx)" strokeDasharray="5 4"><title>Flag threshold</title></line>
      )}
      {[y0, (y0 + y1) / 2, y1].map((v) => <text key={v} x={m.l - 6} y={Y(v) + 4} fontSize={10} textAnchor="end" fill="var(--fa)">{fmt(v)}</text>)}
      {balls.map((b) => <text key={`${id}${b}`} x={X(b)} y={h - m.b + 14} fontSize={10} textAnchor="middle" fill="var(--fa)">{b}</text>)}
      <path d={pts.map(([b, v], k) => `${k ? "L" : "M"}${X(b)},${Y(v)}`).join(" ")} fill="none" stroke="var(--ctx)" strokeWidth={2} />
      {pts.map(([b, v]) => <circle key={b} cx={X(b)} cy={Y(v)} r={4} fill="var(--ctx)"><title>{`Ball ${b}: ${fmt(v, 1)} ${unit}`}</title></circle>)}
      {tl && <line x1={X(tl[0][0])} y1={Y(tl[0][1])} x2={X(tl[1][0])} y2={Y(tl[1][1])} stroke={trend?.flagged ? "var(--rtx)" : "var(--fa)"} strokeWidth={1.5} strokeDasharray="6 4" />}
    </svg>
  );
}

/** Kinematic sequence: angular speed of each segment through the delivery (ms from FFC) with peak markers. */
export function KinSeqCurves({ curves, peaks }: { curves: Record<string, [number, number][]>; peaks?: Record<string, number> }) {
  const w = 560, h = 240, m = { l: 48, r: 12, t: 14, b: 34 };
  const segs = Object.keys(curves).filter((k) => curves[k].length > 1);
  if (!segs.length) return <p className="small mu">Not enough frames to draw the sequence.</p>;
  const all = segs.flatMap((k) => curves[k]);
  const [t0, t1] = ext(all.map((p) => p[0]), 0.02);
  const v1 = Math.max(...all.map((p) => p[1])) * 1.08;
  const X = (t: number) => m.l + ((t - t0) / (t1 - t0)) * (w - m.l - m.r);
  const Y = (v: number) => h - m.b - (v / v1) * (h - m.t - m.b);
  const order = [...segs].sort((a, b) => (peaks?.[a] ?? 0) - (peaks?.[b] ?? 0));
  return (
    <div className="col" style={{ gap: 6 }}>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img"
        aria-label={`Kinematic sequence: peak order ${order.map((k) => SEG_NAME[k] ?? k).join(", then ")}${peaks ? ` (peaks at ${order.map((k) => `${peaks[k]} ms`).join(", ")} from front foot contact)` : ""}.`}>
        <Axes w={w} h={h} m={m} xl="ms from front foot contact" yl="deg/s" />
        {t0 < 0 && t1 > 0 && <line x1={X(0)} x2={X(0)} y1={m.t} y2={h - m.b} stroke="var(--rtx)" strokeDasharray="3 3"><title>Front foot contact</title></line>}
        {t0 < 0 && t1 > 0 && <text x={X(0) + 4} y={m.t + 10} fontSize={10} fill="var(--rtx)">FFC</text>}
        {[0, v1 / 2, v1].map((v) => <text key={v} x={m.l - 6} y={Y(v) + 4} fontSize={10} textAnchor="end" fill="var(--fa)">{fmt(v)}</text>)}
        {[t0, 0, t1].filter((t) => t >= t0 && t <= t1).map((t) => <text key={t} x={X(t)} y={h - m.b + 14} fontSize={10} textAnchor="middle" fill="var(--fa)">{fmt(t)}</text>)}
        {segs.map((k) => (
          <path key={k} d={curves[k].map(([t, v], i) => `${i ? "L" : "M"}${X(t).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")} fill="none"
            stroke={SEG_COLOR[k] ?? "var(--tx)"} strokeWidth={2} />
        ))}
        {peaks && segs.map((k) => {
          const c = curves[k];
          const t = peaks[k];
          if (t == null) return null;
          const near = c.reduce((a, b) => (Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a));
          return (
            <g key={`p${k}`}>
              <line x1={X(near[0])} x2={X(near[0])} y1={Y(near[1])} y2={h - m.b} stroke={SEG_COLOR[k]} strokeOpacity={0.5} strokeDasharray="2 3" />
              <circle cx={X(near[0])} cy={Y(near[1])} r={5} fill={SEG_COLOR[k]} stroke="var(--s1)" strokeWidth={1.5}>
                <title>{`${SEG_NAME[k] ?? k} peak at ${t} ms`}</title>
              </circle>
            </g>
          );
        })}
      </svg>
      <div className="row" style={{ gap: 12 }}>
        {segs.map((k) => <span key={k} className="xs row" style={{ gap: 6 }}><span className="dot" style={{ background: SEG_COLOR[k] }} />{SEG_NAME[k] ?? k}</span>)}
      </div>
    </div>
  );
}

/** Phase timing: run-up strides, gather, delivery stride, front foot contact, follow-through as one bar (ms). */
export function PhaseBar({ phases }: { phases: Record<string, { median: number; sd: number | null; n: number }> }) {
  const parts: [string, string, string][] = [["runup_last_strides_ms", "Run-up (last strides)", "var(--fa)"], ["gather_ms", "Gather", "var(--ctx)"],
    ["delivery_stride_ms", "Delivery stride", "var(--atx)"], ["front_foot_contact_ms", "Front foot contact", "var(--rtx)"],
    ["follow_through_ms", "Follow-through", "var(--gtx)"]];
  const have = parts.filter(([k]) => phases[k]?.median != null);
  const total = have.reduce((s, [k]) => s + phases[k].median, 0);
  if (!have.length || total <= 0) return <p className="small mu">Phase timing needs the run-up and follow-through in view.</p>;
  return (
    <div className="col" style={{ gap: 8 }}>
      <div role="img" aria-label={`Phase timing: ${have.map(([k, n]) => `${n} ${phases[k].median} ms`).join(", ")}.`}
        style={{ display: "flex", height: 26, borderRadius: 8, overflow: "hidden", border: "1px solid var(--line)" }}>
        {have.map(([k, n, c]) => (
          <div key={k} title={`${n}: ${phases[k].median} ms`} style={{ width: `${(100 * phases[k].median) / total}%`, background: c, minWidth: 3 }} />
        ))}
      </div>
      <div className="row" style={{ gap: 14 }}>
        {have.map(([k, n, c]) => (
          <span key={k} className="xs row" style={{ gap: 6 }}><span className="dot" style={{ background: c }} />{n} <b className="mono">{phases[k].median} ms</b>
            {phases[k].sd != null && <span className="mu mono">± {phases[k].sd}</span>}</span>
        ))}
      </div>
    </div>
  );
}
