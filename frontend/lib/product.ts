/* Typed client for the session-centred product APIs (backend app/api/sessions_routes.py, training_routes.py,
   social_routes.py, ask_routes.py). Same auth, errors and sign-in redirect as lib/api.ts. */
import { ApiError, V1, authHeaders, onUnauthorized, request } from "@/lib/api";

const enc = encodeURIComponent;
const json = (body: unknown, method = "POST"): RequestInit => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

// ───────────────────────────── types ─────────────────────────────

export type BowlingType = "fast" | "fast-medium" | "medium" | "spin";
export type Level = "junior" | "club" | "academy" | "first-class" | "international";
export interface Profile {
  name: string; height_cm: number | null; bowling_arm: "right" | "left" | null; bowling_type: BowlingType | null;
  level: Level | null; goal: string | null; updated_at: string | null;
}

export type SessionStatus = "empty" | "processing" | "review" | "ready" | "failed";
export interface SessionRow {
  id: string; date: string; type: "nets" | "match"; notes: string | null; status: SessionStatus; job_id: string | null;
  source_name: string | null; source_duration_s: number | null; message: string | null; created_at: string; updated_at: string;
  deliveries: number; analysed: number; failed: number;
}
export type DeliveryStatus = "detected" | "pending" | "analysing" | "done" | "failed";
export interface DeliveryRow {
  id: string; number: number; status: DeliveryStatus; progress: number; stage: string | null; start_s: number; end_s: number;
  release_s: number | null; detect_confidence: string | null; detect_reason: string | null; analysis_id: string | null;
  ball_speed_kmh: number | null; error_code: string | null; error_message: string | null; clip: boolean;
  analytics?: Record<string, unknown>;
}
export interface Progress {
  session_id: string; status: SessionStatus; message: string | null;
  job: { id: string; status: string; stage: string; progress: number; error_code: string | null; error_message: string | null } | null;
  deliveries: DeliveryRow[];
}

export interface Fix {
  title: string; metric: string; measured: number; unit: string; target_text: string; target_min: number | null; target_max: number | null;
  confidence: string | null; source: string | null; kind: string; severity: number; rank: number;
  balls_outside: number; balls_measured: number; pattern: "consistent" | "occasional" | "one-off";
  best_ball: Evidence | null; worst_ball: Evidence | null;
}
export interface Evidence { delivery: string; number: number; analysis_id: string; value: number; frame: number | null; view: string | null }
export interface BallRow {
  delivery: string; number: number; analysis_id: string; ball_speed_kmh: number | null; outside: number;
  sequence_score: number | null; action_type: string | null;
  metrics: Record<string, { value: number; status: string | null; frame: number | null; view: string | null; confidence: string | null }>;
}
export interface Change { metric: string; name: string; unit: string; before: number; after: number; change: number; better: boolean | null }
export interface Summary {
  deliveries: number; ready: boolean; reason?: string;
  metrics: Record<string, { median: number; iqr: number; q1: number; q3: number; n: number; unit: string; name: string }>;
  ball_speed: { median: number; iqr: number; q1: number; q3: number; n: number } | null;
  best_ball: { delivery: string; number: number; analysis_id: string; why: string; ball_speed_kmh: number | null } | null;
  consistency: {
    score: { score: number; metric_cv_median_pct: number | null; metric_part: number | null; repeatability_part: number | null } | null;
    metrics: Record<string, { mean: number; sd: number; cv_pct: number | null; n: number }>;
    release_point: { points: [number, number][]; mean: [number, number]; sd: [number, number]; ellipse_95: { axes: [number, number]; angle_deg: number }; unit: string } | null;
    repeatability: { mean_dtw_bh: number; pairs: number; score: number; space: string } | null;
    anomalies: { delivery: string; number: number; metrics: { metric: string; z: number; value: number; mean: number }[] }[];
  };
  fatigue: { metrics: Record<string, { slope_per_ball: number; change_first_to_last: number; p_value: number; flagged: boolean; direction: string }>;
    flags: { metric: string; name: string; text: string; direction: string; change_first_to_last: number }[];
    ball_speed: { flagged: boolean; direction: string; change_first_to_last: number } | null };
  kinematic_sequence: { median_score: number; deliveries: number; typical_order: string[]; typical_order_share: number;
    peak_ms_from_ffc: Record<string, number>; peak_deg_s: Record<string, number>; proximal_to_distal_share: number;
    curves: Record<string, [number, number][]> } | null;
  action_type: { type: string; share: number; deliveries: number; counts: Record<string, number>; low_confidence: boolean } | null;
  phases: Record<string, { median: number; sd: number | null; n: number }> | null;
  com: { unit: string; forward_bfc: number | null; forward_ffc: number | null; forward_release: number | null; braking_ratio: number | null } | null;
  fixes: Fix[];
  strengths: { metric: string; name: string; text: string; share_on_target?: number; balls_measured?: number }[];
  per_ball: BallRow[];
}
export interface SessionSummary extends Summary {
  session: SessionRow;
  vs_previous: { session_id: string; date: string; type: string; changes: Change[];
    ball_speed: { before: number; after: number; change: number } | null; consistency: { before: number; after: number; change: number } | null } | null;
}

export interface PlanItem { id: string; kind: "drill" | "cue" | "rest" | "retest"; metric: string | null; title?: string; text: string; done: boolean }
export interface PlanDay { day: number; date: string; kind: "bowl" | "rest" | "retest"; items: PlanItem[] }
export interface Plan {
  id: string; source_session_id: string; start_date: string; end_date: string;
  fixes: { metric: string; title: string; unit: string; baseline: number; target_text: string | null }[];
  days: PlanDay[]; progress: { done: number; total: number; today: number | null; days_left: number };
  retest_due: boolean;
  retest: { session_id: string; date: string; changes: Change[]; improved: number; measured: number } | null;
}

export interface Dashboard {
  profile: Profile; onboarded: boolean; sessions: number;
  focus: { metric: string; title: string; measured: number; unit: string; target_text: string | null; session_id: string; session_date: string;
    pattern: string | null; balls_outside: number | null; balls_measured: number | null; cue: string | null; drill: string | null } | null;
  latest_session: (SessionRow & { ball_speed: Summary["ball_speed"]; consistency: number | null; action_type: string | null }) | null;
  trends: { metric: string | null; metric_name: string | null; unit: string | null;
    points: { session_id: string; date: string; ball_speed: number | null; consistency: number | null; focus_metric: number | null }[] };
  workload: { this_week: number; acwr: number | null; chronic_4wk_mean: number; flags: string[] };
  plan: { id: string; progress: Plan["progress"]; today: PlanDay | null; retest_due: boolean; retest: Plan["retest"]; fixes: Plan["fixes"] } | null;
}

export type AnnotationKind = "line" | "angle" | "circle" | "freehand" | "text";
export interface Annotation { id: string; frame: number; kind: AnnotationKind; points: [number, number][]; text?: string | null; color: string }
export interface Comment { id: string; frame: number; text: string; author: string; created_at: string }
export interface ShareLink { token: string; kind: "session" | "delivery"; id: string; path: string; views: number; created_at: string }
export interface AskAnswer { available: boolean; answer: string; citations: { id: string; label: string }[]; no_data: boolean; checked: boolean; documents: number }

// ───────────────────────────── calls ─────────────────────────────

export const getProfile = () => request<Profile>("/profile");
export const putProfile = (p: Partial<Profile> & { name: string }) => request<Profile>("/profile", json(p, "PUT"));
export const getDashboard = () => request<Dashboard>("/dashboard");

export const listSessions = () => request<SessionRow[]>("/sessions");
export const createSession = (b: { date?: string; type?: "nets" | "match"; notes?: string }) => request<SessionRow>("/sessions", json(b));
export const getSession = (id: string) => request<SessionRow>(`/sessions/${enc(id)}`);
export const patchSession = (id: string, b: { date?: string; type?: "nets" | "match"; notes?: string }) =>
  request<SessionRow>(`/sessions/${enc(id)}`, json(b, "PATCH"));
export const deleteSession = (id: string) => request<{ deleted: string }>(`/sessions/${enc(id)}`, { method: "DELETE" });
export const getProgress = (id: string) => request<Progress>(`/sessions/${enc(id)}/progress`);
export const getSummary = (id: string) => request<SessionSummary>(`/sessions/${enc(id)}/summary`);
export const getSessionLinks = (id: string) => request<{ query: string; expires_at: number }>(`/sessions/${enc(id)}/links`);
export const analyseSession = (id: string, all = false) =>
  request<{ job_id: string; deliveries: number }>(`/sessions/${enc(id)}/analyse${all ? "?all=true" : ""}`, { method: "POST" });
export const mergeDeliveries = (sid: string, ids: string[]) =>
  request<{ delivery_id: string; job_id: string | null }>(`/sessions/${enc(sid)}/deliveries/merge`, json({ delivery_ids: ids }));
export const splitDelivery = (sid: string, did: string, at_s: number) =>
  request<{ delivery_ids: string[]; job_id: string | null }>(`/sessions/${enc(sid)}/deliveries/${enc(did)}/split`, json({ at_s }));
export const trimDelivery = (sid: string, did: string, start_s: number, end_s: number) =>
  request<{ delivery_id: string; job_id: string | null }>(`/sessions/${enc(sid)}/deliveries/${enc(did)}`, json({ start_s, end_s }, "PATCH"));
export const deleteDelivery = (sid: string, did: string) =>
  request<{ deleted: string }>(`/sessions/${enc(sid)}/deliveries/${enc(did)}`, { method: "DELETE" });
export const addDelivery = (sid: string, release_s: number) =>
  request<{ delivery_id: string; job_id: string | null }>(`/sessions/${enc(sid)}/deliveries`, json({ release_s }));
export const thumbUrl = (sid: string, did: string, q: string, f = 0.5) => `${V1}/sessions/${enc(sid)}/deliveries/${enc(did)}/thumb.jpg?f=${f}&${q}`;
export const sourceUrl = (sid: string, did: string, q: string) => `${V1}/sessions/${enc(sid)}/deliveries/${enc(did)}/source?${q}`;
export const sessionPdfUrl = (sid: string, q: string) => `${V1}/sessions/${enc(sid)}/pdf?${q}`;

export const getPlan = () => request<Plan | null>("/plans/current");
export const createPlan = (session_id: string) => request<Plan>("/plans", json({ session_id }));
export const checkPlanItem = (planId: string, item_id: string, done: boolean) =>
  request<{ item_id: string; done: boolean; progress: { done: number; total: number } }>(`/plans/${enc(planId)}/items`, json({ item_id, done }, "PATCH"));
export const archivePlan = (planId: string) => request<{ archived: string }>(`/plans/${enc(planId)}`, { method: "DELETE" });

export const getAnnotations = (aid: string) => request<{ items: Annotation[] }>(`/analysis/${enc(aid)}/annotations`);
export const putAnnotations = (aid: string, items: Annotation[]) => request<{ items: Annotation[] }>(`/analysis/${enc(aid)}/annotations`, json({ items }, "PUT"));
export const getComments = (aid: string) => request<{ items: Comment[] }>(`/analysis/${enc(aid)}/comments`);
export const addComment = (aid: string, frame: number, text: string) => request<Comment>(`/analysis/${enc(aid)}/comments`, json({ frame, text }));
export const deleteComment = (aid: string, cid: string) => request<{ deleted: string }>(`/analysis/${enc(aid)}/comments/${enc(cid)}`, { method: "DELETE" });

export const createShare = (kind: "session" | "delivery", id: string) => request<ShareLink>("/share", json({ kind, id }));
export const revokeShare = (token: string) => request<{ revoked: string }>(`/share/${enc(token)}`, { method: "DELETE" });
export async function openShare(token: string): Promise<Record<string, unknown>> {
  const res = await fetch(`${V1}/public/share/${enc(token)}`, { cache: "no-store" });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new ApiError(body && typeof body.code === "string" ? body : { code: `HTTP_${res.status}`, message: "This link doesn't work.", fix: "Ask for a new link." }, res.status);
  }
  return res.json();
}

export const ask = (question: string, history: { role: "user" | "assistant"; text: string }[], page?: { session_id?: string; analysis_id?: string }) =>
  request<AskAnswer>("/ask", json({ question, history, page }));

export const POSE_MODEL_URL = `${V1}/public/models/pose-lite.task`;

/** Multipart upload with progress (XHR). field: "video" for one long video, "clips" for several clips. */
export function uploadToSession(sid: string, files: File[], mode: "video" | "clips", opts: { review?: boolean; fps?: number },
  onProgress?: (fraction: number) => void, signal?: AbortSignal): Promise<{ job_id?: string | null; delivery_ids?: string[] }> {
  const form = new FormData();
  if (mode === "video") form.append("video", files[0], files[0].name);
  else files.forEach((f) => form.append("clips", f, f.name));
  if (opts.review) form.append("review", "1");
  if (opts.fps) form.append("fps", String(Math.round(opts.fps)));
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${V1}/sessions/${enc(sid)}/${mode === "video" ? "upload" : "clips"}`);
    xhr.responseType = "json";
    xhr.timeout = 30 * 60_000;
    authHeaders().forEach((v, k) => xhr.setRequestHeader(k, v));
    xhr.upload.onprogress = (ev) => { if (ev.lengthComputable && onProgress) onProgress(ev.loaded / ev.total); };
    const onAbort = () => xhr.abort();
    signal?.addEventListener("abort", onAbort, { once: true });
    xhr.onabort = () => reject(new ApiError({ code: "CANCELLED", message: "Upload cancelled.", fix: "Start the upload again." }));
    xhr.ontimeout = () => reject(new ApiError({ code: "TIMEOUT", message: "The upload took too long.", fix: "Check your connection and try again." }));
    xhr.onerror = () => reject(new ApiError({ code: "NETWORK", message: "The upload failed.", fix: "Check the connection to the BowlIQ server." }));
    xhr.onload = () => {
      signal?.removeEventListener("abort", onAbort);
      if (xhr.status === 401) onUnauthorized();
      const body = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300) resolve(body ?? {});
      else if (body && typeof body.code === "string") reject(new ApiError(body, xhr.status));
      else reject(new ApiError({ code: `HTTP_${xhr.status}`, message: `Upload failed (${xhr.status}).`, fix: "Try again." }, xhr.status));
    };
    xhr.send(form);
  });
}
