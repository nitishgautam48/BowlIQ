/** storage/analyses/{id}/body3d.json — written by backend app/pipeline/body3d/run.py. World: metres, y up, +z down
 *  the pitch from the bowler's popping crease (z = 0), x = the bowler's left. */
export interface Body3D {
  version: number;
  source: "lifted" | "smplx" | "measured";
  label: string;
  measured: boolean;
  fps: number;
  window: [number, number];
  frames: number;
  events: Record<"bfc" | "ffc" | "release", { frame: number; frame_in_clip: number; t: number }>;
  contacts: { back: [number, number]; front: [number, number] };
  scale: { height_m: number; height_source: string; factor: number };
  bowling_arm: "right" | "left";
  front_leg: "right" | "left";
  back_leg: "right" | "left";
  joints: string[];
  parents: number[];
  positions: (number | null)[][][];
  angles: Record<string, (number | null)[]>;
  com: (number | null)[][];
  com_velocity: (number | null)[][];
  pitch: { popping_to_stumps: number; stumps_apart: number; return_crease_half: number; stump_height: number; wicket_width: number; pitch_width: number };
  notes: string[];
  /** How the clip was filmed (side-on, oblique, front-on, behind). */
  camera_view?: string | null;
  /** false: the depth along the pitch wasn't recoverable (front-on / behind, or a collapsed stride); notes say why. */
  reliable?: boolean;
  /** Front-to-back ankle distance along the pitch at FFC, in body heights (a delivery stride is about 0.6–0.9). */
  stride_height?: number;
}

export type V3 = [number, number, number];

/** Index of the first joint name present (SMPL names or the lifted skeleton's H36M names). */
export function jointIndex(b: Body3D, ...names: string[]): number {
  for (const n of names) {
    const i = b.joints.indexOf(n);
    if (i >= 0) return i;
  }
  return -1;
}

export function side(b: Body3D, s: "left" | "right", part: string): number {
  return jointIndex(b, `${s}_${part}`, `${s[0]}_${part}`);
}

export function pos(b: Body3D, f: number, j: number): V3 | null {
  const p = b.positions[Math.max(0, Math.min(b.frames - 1, f))]?.[j];
  return p && p.every((x) => x != null) ? (p as V3) : null;
}

/** Per-frame angular speed (deg/s) of each joint's bone (joint → its parent), for the heat colouring. */
export function boneSpeeds(b: Body3D): number[][] {
  const out: number[][] = [];
  for (let f = 0; f < b.frames; f++) {
    const row: number[] = [];
    for (let j = 0; j < b.joints.length; j++) {
      const p = b.parents[j];
      const g = Math.min(b.frames - 1, f + 1), h = Math.max(0, f - 1);
      const a1 = p >= 0 ? pos(b, h, j) : null, a0 = p >= 0 ? pos(b, h, p) : null;
      const b1 = p >= 0 ? pos(b, g, j) : null, b0 = p >= 0 ? pos(b, g, p) : null;
      if (!a1 || !a0 || !b1 || !b0 || g === h) { row.push(0); continue; }
      const u = sub(a1, a0), v = sub(b1, b0);
      const c = dot(u, v) / (len(u) * len(v) + 1e-9);
      row.push((Math.acos(Math.max(-1, Math.min(1, c))) * 180) / Math.PI * b.fps / (g - h));
    }
    out.push(row);
  }
  return out;
}

export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const mul = (a: V3, s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const len = (a: V3) => Math.hypot(a[0], a[1], a[2]);
export const norm = (a: V3): V3 => mul(a, 1 / (len(a) || 1));

/** Heat colour: cool blue (still) → amber → red (≥ maxDegS). */
export function heat(v: number, maxDegS = 1500): string {
  const t = Math.max(0, Math.min(1, v / maxDegS));
  const hue = 210 - 210 * t;
  return `hsl(${hue}, 85%, ${55 - 10 * t}%)`;
}

export function hasWebGL(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}
