"use client";
/* "Action card": a 1080×1350 PNG of one delivery for sharing (release frame, ball speed, top fix, key numbers).
   Drawn on a canvas in the browser; the frame is fetched as a blob so the canvas isn't tainted. */
import { useState } from "react";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { frameUrl } from "@/lib/api";
import { fmtDate, fmtVal } from "@/lib/format";
import type { AnalysisResult } from "@/types/analysis";

const W = 1080, H = 1350;

async function loadImage(url: string): Promise<HTMLImageElement | null> {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const blob = await res.blob();
    const u = URL.createObjectURL(blob);
    return await new Promise((resolve) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => resolve(null);
      img.src = u;
    });
  } catch { return null; }
}

function wrap(ctx: CanvasRenderingContext2D, text: string, x: number, y: number, max: number, lh: number, lines = 3): number {
  const words = text.split(/\s+/);
  let line = "", n = 0;
  for (const w of words) {
    const t = line ? `${line} ${w}` : w;
    if (ctx.measureText(t).width > max && line) {
      ctx.fillText(n === lines - 1 ? `${line}…` : line, x, y + n * lh);
      if (++n >= lines) return y + n * lh;
      line = w;
    } else line = t;
  }
  if (line) ctx.fillText(line, x, y + n * lh), n++;
  return y + n * lh;
}

export async function drawActionCard(res: AnalysisResult, q: string): Promise<Blob> {
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const g = c.getContext("2d")!;
  const font = (w: number, s: number) => `${w} ${s}px Inter, "Segoe UI", system-ui, sans-serif`;
  g.fillStyle = "#0B0F0D"; g.fillRect(0, 0, W, H);
  const grad = g.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, "rgba(43,213,118,0.16)"); grad.addColorStop(1, "rgba(43,213,118,0)");
  g.fillStyle = grad; g.fillRect(0, 0, W, H);

  // header
  g.fillStyle = "#2BD576"; g.beginPath(); g.arc(88, 92, 20, 0, Math.PI * 2); g.fill();
  g.fillStyle = "#FFFFFF"; g.font = font(700, 40); g.fillText("BowlIQ", 124, 106);
  g.fillStyle = "#9AA5A0"; g.font = font(500, 28); g.textAlign = "right";
  g.fillText(fmtDate(res.created_at), W - 64, 104); g.textAlign = "left";

  // release frame
  const img = await loadImage(frameUrl(res.id, res.events.release.frame, q));
  const fx = 64, fy = 160, fw = W - 128, fh = 560;
  g.save();
  g.beginPath(); g.roundRect(fx, fy, fw, fh, 28); g.clip();
  g.fillStyle = "#000"; g.fillRect(fx, fy, fw, fh);
  if (img) {
    const s = Math.max(fw / img.width, fh / img.height);
    const iw = img.width * s, ih = img.height * s;
    g.drawImage(img, fx + (fw - iw) / 2, fy + (fh - ih) / 2, iw, ih);
  }
  g.restore();
  g.fillStyle = "rgba(0,0,0,0.6)"; g.beginPath(); g.roundRect(fx + 20, fy + 20, 170, 48, 24); g.fill();
  g.fillStyle = "#FFFFFF"; g.font = font(600, 24); g.fillText("Release", fx + 54, fy + 52);

  // speed
  let y = 800;
  const bs = res.ball_speed.value_kmh;
  g.fillStyle = "#FFFFFF"; g.font = font(800, 150);
  g.fillText(bs != null ? String(Math.round(bs)) : "–", 64, y + 110);
  const sw = g.measureText(bs != null ? String(Math.round(bs)) : "–").width;
  g.fillStyle = "#9AA5A0"; g.font = font(500, 36); g.fillText(bs != null ? "km/h" : "speed not measured", 64 + sw + 18, y + 108);

  // top fix
  y += 180;
  const f = res.findings[0];
  g.fillStyle = "#2BD576"; g.font = font(700, 24); g.fillText(f ? "TOP FIX" : "HEADLINE", 64, y);
  g.fillStyle = "#FFFFFF"; g.font = font(600, 40);
  y = wrap(g, f ? f.title : res.report.headline_insight, 64, y + 52, W - 128, 50, 2);

  // three measured numbers
  const ms = res.metrics.filter((m) => m.value != null && m.status !== "not_measured").slice(0, 3);
  const cw = (W - 128 - 32) / 3;
  ms.forEach((m, i) => {
    const x = 64 + i * (cw + 16);
    g.fillStyle = "rgba(255,255,255,0.06)"; g.beginPath(); g.roundRect(x, H - 250, cw, 150, 20); g.fill();
    g.fillStyle = "#FFFFFF"; g.font = font(700, 44); g.fillText(fmtVal(m.value, m.unit), x + 24, H - 180);
    g.fillStyle = "#9AA5A0"; g.font = font(500, 22); wrap(g, m.name, x + 24, H - 140, cw - 48, 26, 2);
  });
  g.fillStyle = "#5C6662"; g.font = font(500, 22); g.fillText("Measured from video with BowlIQ", 64, H - 50);

  return new Promise((resolve, reject) => c.toBlob((b) => (b ? resolve(b) : reject(new Error("Canvas export failed"))), "image/png"));
}

export function ActionCardButton({ res, q }: { res: AnalysisResult; q: string | null }) {
  const flash = useToast();
  const [busy, setBusy] = useState(false);
  const make = async () => {
    if (!q) return;
    setBusy(true);
    try {
      const blob = await drawActionCard(res, q);
      const file = new File([blob], `bowliq-action-card-${res.id}.png`, { type: "image/png" });
      if (navigator.canShare?.({ files: [file] })) {
        await navigator.share({ files: [file], title: "My bowling action" }).catch(() => {});
      } else {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = file.name;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
        flash("Action card saved");
      }
    } catch { flash("Couldn't make the action card"); } finally { setBusy(false); }
  };
  return <button className="btn sm" onClick={make} disabled={busy || !q}><Icon name="card" size={16} />{busy ? "Making…" : "Action card"}</button>;
}
