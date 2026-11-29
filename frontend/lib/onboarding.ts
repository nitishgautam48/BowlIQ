/* First-visit onboarding state (this device). */
export const ONBOARD_KEY = "bowliq.onboarding.v1";

export function markOnboarded(v: "done" | "skipped") {
  try { localStorage.setItem(ONBOARD_KEY, v); } catch { /* private mode */ }
}

export function onboardingState(): string | null {
  try { return localStorage.getItem(ONBOARD_KEY); } catch { return "skipped"; }
}
