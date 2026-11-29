"use client";
/* The 3D scene (React Three Fiber + drei). Loaded lazily by Body3DPanel (next/dynamic, no SSR). */
import { Suspense, useEffect, useMemo, useRef } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { CameraControls, ContactShadows, Html, Line, useAnimations, useGLTF } from "@react-three/drei";
import * as THREE from "three";
import { type Body3D, type V3, add, boneSpeeds, heat, jointIndex, mul, norm, pos, side, sub } from "@/lib/body3d";

export type Preset = "side" | "front" | "top" | "behind";
export interface Overlays { angles: boolean; trail: boolean; com: boolean; heat: boolean; contacts: boolean }

const BODY_COLOR = "#d5d9e0";
const GHOST_COLOR = "#38BDF8";

// ───────────────────────────── pitch ─────────────────────────────

/** Where the pitch goes sideways so the bowler lands on the chosen side of the stumps: over the wicket the bowler is on
 *  the side away from the bowling arm (facing +z with y up, right-arm → +x), round the wicket the other side. Works
 *  from the body's actual landing point, so older analyses placed on the wrong side are corrected too. */
export function pitchShift(body: Body3D, wicket: "over" | "round"): number {
  const fa = pos(body, body.events.ffc.frame, side(body, body.front_leg === "left" ? "left" : "right", "ankle"));
  if (!fa) return 0;
  const away = body.bowling_arm === "left" ? -1 : 1;  // over the wicket: +x for a right-armer
  const want = 0.35 * (wicket === "over" ? away : -away);
  return fa[0] - want;
}

function Pitch({ p, ground, shift = 0 }: { p: Body3D["pitch"]; ground: string; shift?: number }) {
  const b = -p.popping_to_stumps, s = p.stumps_apart + b, half = p.pitch_width / 2, rc = p.return_crease_half;
  const line = (x0: number, z0: number, x1: number, z1: number, k: string) => {
    const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, lx = Math.abs(x1 - x0), lz = Math.abs(z1 - z0);
    return (
      <mesh key={k} position={[cx, 0.003, cz]} rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[Math.max(lx, 0.05), Math.max(lz, 0.05)]} />
        <meshStandardMaterial color="#eef0f2" roughness={0.9} />
      </mesh>
    );
  };
  const stumps = (z: number, k: string) => (
    <group key={k} position={[0, 0, z]}>
      {[-1, 0, 1].map((i) => (
        <mesh key={i} position={[i * (p.wicket_width / 2 - 0.019), p.stump_height / 2, 0]} castShadow>
          <cylinderGeometry args={[0.018, 0.018, p.stump_height, 12]} />
          <meshStandardMaterial color="#e9dfc6" roughness={0.6} />
        </mesh>
      ))}
      {[-0.5, 0.5].map((i) => (
        <mesh key={`b${i}`} position={[i * (p.wicket_width / 2), p.stump_height + 0.008, 0]} rotation={[0, 0, Math.PI / 2]} castShadow>
          <cylinderGeometry args={[0.008, 0.008, p.wicket_width / 2 - 0.004, 8]} />
          <meshStandardMaterial color="#e9dfc6" roughness={0.6} />
        </mesh>
      ))}
    </group>
  );
  return (
    <group position={[shift, 0, 0]}>
      <mesh position={[0, -0.001, 9]} rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[60, 60]} />
        <meshStandardMaterial color={ground} roughness={1} />
      </mesh>
      <mesh position={[0, 0.001, (b - 2.44 + s + 2.44) / 2]} rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
        <planeGeometry args={[p.pitch_width, s - b + 4.88]} />
        <meshStandardMaterial color="#56644a" roughness={0.95} />
      </mesh>
      {/* bowling end: popping crease (z = 0), bowling crease through the stumps, return creases */}
      {line(-half, 0, half, 0, "pop1")}
      {line(-rc, b, rc, b, "bowl1")}
      {line(-rc, 0, -rc, b - 1.22, "ret1")}
      {line(rc, 0, rc, b - 1.22, "ret2")}
      {/* striker's end */}
      {line(-half, s - p.popping_to_stumps, half, s - p.popping_to_stumps, "pop2")}
      {line(-rc, s, rc, s, "bowl2")}
      {line(-rc, s - p.popping_to_stumps, -rc, s + 1.22, "ret3")}
      {line(rc, s - p.popping_to_stumps, rc, s + 1.22, "ret4")}
      {stumps(b, "s1")}
      {stumps(s, "s2")}
    </group>
  );
}

// ───────────────────────────── body (animated GLB) ─────────────────────────────

function BodyModel({ url, frame, fps, ghost = false }: { url: string; frame: number; fps: number; ghost?: boolean }) {
  // our GLBs aren't Draco/Meshopt-compressed: skip the decoders (they need WebAssembly, which the app's CSP blocks)
  const { scene, animations } = useGLTF(url, false, false);
  const group = useRef<THREE.Group>(null);
  const { actions, mixer } = useAnimations(animations, group);
  useMemo(() => {
    const mat = new THREE.MeshStandardMaterial({
      color: ghost ? GHOST_COLOR : BODY_COLOR, roughness: 0.82, metalness: 0,
      transparent: ghost, opacity: ghost ? 0.32 : 1, depthWrite: !ghost,
    });
    scene.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh) {
        m.material = mat;
        m.castShadow = !ghost;
        m.receiveShadow = !ghost;
        m.frustumCulled = false; // skinned: the bind-pose bounds don't follow the animation
      }
    });
  }, [scene, ghost]);
  useEffect(() => {
    const a = actions.delivery ?? Object.values(actions)[0];
    if (!a) return;
    a.play();
    a.paused = true;
  }, [actions]);
  useFrame(() => {
    const a = actions.delivery ?? Object.values(actions)[0];
    if (!a) return;
    a.time = Math.max(0, frame) / fps;
    mixer.update(0);
  });
  return <group ref={group}><primitive object={scene} /></group>;
}

// ───────────────────────────── overlays ─────────────────────────────

/* Labels stay mounted and are hidden instead (unmounting drei <Html> during a React 19 render logs a warning). */
function Label({ at, text, color, hidden = false }: { at: V3; text: string; color: string; hidden?: boolean }) {
  return (
    <Html position={at} center zIndexRange={[10, 0]} style={{ pointerEvents: "none", display: hidden ? "none" : undefined }}>
      <span style={{ background: "rgba(10,11,13,0.78)", color, border: `1px solid ${color}`, borderRadius: 6,
        padding: "1px 6px", fontSize: 11, fontWeight: 600, whiteSpace: "nowrap", fontFamily: "system-ui, sans-serif" }}>{text}</span>
    </Html>
  );
}

function Arc({ joint, a, c, value, color, label, hidden }: { joint: V3; a: V3; c: V3; value: number | null; color: string; label: string; hidden: boolean }) {
  const u = norm(sub(a, joint)), v = norm(sub(c, joint));
  const r = 0.14;
  const pts: V3[] = [];
  for (let i = 0; i <= 16; i++) {
    const t = i / 16;
    pts.push(add(joint, mul(norm(add(mul(u, 1 - t), mul(v, t))), r)));
  }
  const mid = add(joint, mul(norm(add(u, v)), r * 1.9));
  return (
    <group>
      <Line points={pts} color={color} lineWidth={2.5} />
      <Line points={[add(joint, mul(u, r * 1.4)), joint, add(joint, mul(v, r * 1.4))]} color={color} lineWidth={1} transparent opacity={0.6} />
      <Label at={mid} text={value != null ? `${label} ${value.toFixed(0)}°` : `${label} –`} color={color} hidden={hidden} />
    </group>
  );
}

function AngleArcs({ b, f, hidden }: { b: Body3D; f: number; hidden: boolean }) {
  const at = (j: number) => (j >= 0 ? pos(b, f, j) : null);
  const items: { j: number; a: number; c: number; key: string; label: string; color: string }[] = [
    { j: side(b, b.front_leg, "knee"), a: side(b, b.front_leg, "hip"), c: side(b, b.front_leg, "ankle"), key: "front_knee", label: "Front knee", color: "#F87171" },
    { j: side(b, b.back_leg, "knee"), a: side(b, b.back_leg, "hip"), c: side(b, b.back_leg, "ankle"), key: "back_knee", label: "Back knee", color: "#38BDF8" },
    { j: side(b, b.bowling_arm, "elbow"), a: side(b, b.bowling_arm, "shoulder"), c: side(b, b.bowling_arm, "wrist"), key: "bowling_elbow", label: "Elbow", color: "#2BD576" },
  ];
  const pel = at(jointIndex(b, "pelvis")), neck = at(jointIndex(b, "neck", "thorax"));
  return (
    <group>
      {items.map((it) => {
        const J = at(it.j), A = at(it.a), C = at(it.c);
        const z: V3 = [0, -50, 0];  // missing joint this frame: park the arc out of view, keep it mounted
        return <Arc key={it.key} joint={J ?? z} a={A ?? add(z, [0, 1, 0])} c={C ?? add(z, [1, 0, 0])}
          value={b.angles[it.key]?.[f] ?? null} color={it.color} label={it.label} hidden={hidden || !(J && A && C)} />;
      })}
      <Arc joint={pel ?? [0, -50, 0]} a={add(pel ?? [0, -50, 0], [0, 1, 0])} c={neck ?? [0, -49, 0.1]}
        value={b.angles.trunk_flexion?.[f] ?? null} color="#F5A524" label="Trunk" hidden={hidden || !(pel && neck)} />
    </group>
  );
}

function WristTrail({ b, f }: { b: Body3D; f: number }) {
  const w = side(b, b.bowling_arm, "wrist");
  const all = useMemo(() => {
    const out: V3[] = [];
    for (let i = 0; i < b.frames; i++) {
      const p = pos(b, i, w);
      if (p) out.push(p);
    }
    return out;
  }, [b, w]);
  const past = useMemo(() => {
    const out: V3[] = [];
    for (let i = 0; i <= f; i++) {
      const p = pos(b, i, w);
      if (p) out.push(p);
    }
    return out;
  }, [b, w, f]);
  if (w < 0 || all.length < 2) return null;
  return (
    <group>
      <Line points={all} color="#2BD576" lineWidth={1} transparent opacity={0.25} />
      {past.length >= 2 && <Line points={past} color="#2BD576" lineWidth={3} />}
    </group>
  );
}

function ComMarker({ b, f, hidden }: { b: Body3D; f: number; hidden: boolean }) {
  const c = b.com[f], v = b.com_velocity[f];
  const ok = !!c && !c.some((x) => x == null) && !!v && !v.some((x) => x == null);
  const p = (ok ? c : [0, -50, 0]) as V3, vel = (ok ? v : [0, 0, 1]) as V3;
  const tip = add(p, mul(vel, 0.12)); // 0.12 s of travel
  const speed = Math.hypot(vel[0], vel[2]);
  return (
    <group>
      <mesh position={p}><sphereGeometry args={[0.045, 20, 16]} /><meshStandardMaterial color="#F5A524" emissive="#7a4a00" /></mesh>
      <Line points={[p, tip]} color="#F5A524" lineWidth={3} />
      <mesh position={tip} quaternion={new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3(...norm(sub(tip, p))))}>
        <coneGeometry args={[0.035, 0.09, 12]} /><meshStandardMaterial color="#F5A524" />
      </mesh>
      <Label at={add(tip, [0, 0.12, 0])} text={`COM ${speed.toFixed(1)} m/s`} color="#F5A524" hidden={hidden || !ok} />
    </group>
  );
}

function JointHeat({ b, f, speeds }: { b: Body3D; f: number; speeds: number[][] }) {
  return (
    <group>
      {b.joints.map((n, j) => {
        const p = pos(b, f, j);
        return p ? (
          <mesh key={n} position={p}>
            <sphereGeometry args={[0.03, 12, 10]} />
            <meshBasicMaterial color={heat(speeds[f]?.[j] ?? 0)} depthTest={false} transparent opacity={0.95} />
          </mesh>
        ) : null;
      })}
    </group>
  );
}

function Contacts({ b, f }: { b: Body3D; f: number }) {
  const rings = ([["back", b.back_leg], ["front", b.front_leg]] as const).map(([k, s]) => {
    const [a0, a1] = b.contacts[k];
    const p = pos(b, a0, side(b, s, "ankle"));
    return p ? { k, p, on: f >= a0 && f <= a1 } : null;
  });
  return (
    <group>
      {rings.map((r) => r && (
        <mesh key={r.k} position={[r.p[0], 0.006, r.p[2]]} rotation={[-Math.PI / 2, 0, 0]}>
          <ringGeometry args={[0.09, 0.13, 32]} />
          <meshBasicMaterial color={r.k === "front" ? "#F87171" : "#38BDF8"} transparent opacity={r.on ? 0.95 : 0.3} />
        </mesh>
      ))}
    </group>
  );
}

// ───────────────────────────── camera ─────────────────────────────

function CameraRig({ preset, target }: { preset: Preset; target: V3 }) {
  const ref = useRef<CameraControls>(null);
  const first = useRef(true);
  const { invalidate } = useThree();
  useEffect(() => {
    const t = target;
    const off: Record<Preset, V3> = { side: [4.6, 0.35, 0.2], front: [0.3, 0.6, 7.5], top: [0, 7.5, 0.01], behind: [0.2, 0.9, -6.5] };
    const p = add(t, off[preset]);
    ref.current?.setLookAt(p[0], p[1], p[2], t[0], t[1], t[2], !first.current); // smooth after the first frame
    first.current = false;
    invalidate();
  }, [preset, target, invalidate]);
  return <CameraControls ref={ref} minDistance={1.5} maxDistance={30} maxPolarAngle={Math.PI / 2 - 0.02} smoothTime={0.45} />;
}

// ───────────────────────────── scene ─────────────────────────────

export default function Viewer({ body, glbUrl, frame, preset, overlays, ghost, background, ground, wicket = "over" }: {
  body: Body3D; glbUrl: string; frame: number; preset: Preset; overlays: Overlays;
  ghost?: { body: Body3D; glbUrl: string } | null; background: string; ground: string; wicket?: "over" | "round";
}) {
  const shift = useMemo(() => pitchShift(body, wicket), [body, wicket]);
  const f = Math.max(0, Math.min(body.frames - 1, Math.round(frame)));
  const speeds = useMemo(() => (overlays.heat ? boneSpeeds(body) : []), [body, overlays.heat]);
  const target = useMemo<V3>(() => {
    const p = pos(body, body.events.ffc.frame, jointIndex(body, "pelvis"));
    return p ? [p[0], 0.95, p[2]] : [0, 0.95, 0];
  }, [body]);
  // ghost aligned at release: same time relative to release, same pitch placement (both are placed by their FFC)
  const gf = ghost ? frame - body.events.release.frame + ghost.body.events.release.frame : 0;
  return (
    <Canvas shadows dpr={[1, 1.75]} camera={{ fov: 40, near: 0.05, far: 200, position: [6, 1.5, 0] }}
      gl={{ antialias: true, powerPreference: "high-performance" }} style={{ width: "100%", height: "100%" }}>
      <color attach="background" args={[background]} />
      <fog attach="fog" args={[background, 18, 45]} />
      <hemisphereLight args={["#dfe6ee", "#1a1d22", 0.55]} />
      <directionalLight position={[4, 7, 3]} intensity={1.6} castShadow shadow-mapSize={[1024, 1024]}
        shadow-camera-left={-5} shadow-camera-right={5} shadow-camera-top={5} shadow-camera-bottom={-5} shadow-bias={-0.0004} />
      {/* subtle cool rim light from behind */}
      <directionalLight position={[-3, 3, -6]} intensity={1.1} color="#9cc7ff" />
      <Pitch p={body.pitch} ground={ground} shift={shift} />
      <ContactShadows position={[0, 0.004, target[2]]} scale={10} blur={2.4} far={2.5} opacity={0.55} resolution={256} />
      <Suspense fallback={null}>
        <BodyModel url={glbUrl} frame={f} fps={body.fps} />
        {ghost && <BodyModel url={ghost.glbUrl} frame={Math.max(0, Math.min(ghost.body.frames - 1, gf))} fps={ghost.body.fps} ghost />}
      </Suspense>
      {overlays.trail && <WristTrail b={body} f={f} />}
      {overlays.contacts && <Contacts b={body} f={f} />}
      <group visible={overlays.com}><ComMarker b={body} f={f} hidden={!overlays.com} /></group>
      {overlays.heat && <JointHeat b={body} f={f} speeds={speeds} />}
      <group visible={overlays.angles}><AngleArcs b={body} f={f} hidden={!overlays.angles} /></group>
      <CameraRig preset={preset} target={target} />
    </Canvas>
  );
}
