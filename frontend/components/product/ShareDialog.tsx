"use client";
/* Read-only share link for a session or a delivery: create (or reuse), copy, revoke. */
import { useEffect, useRef, useState } from "react";
import { Icon } from "@/components/Icons";
import { useToast } from "@/components/Toast";
import { toApiError } from "@/lib/api";
import { type ShareLink, createShare, revokeShare } from "@/lib/product";

export function ShareDialog({ kind, id, onClose, extra }: { kind: "session" | "delivery"; id: string; onClose: () => void; extra?: React.ReactNode }) {
  const flash = useToast();
  const [link, setLink] = useState<ShareLink | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const close = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    close.current?.focus();
    createShare(kind, id).then(setLink).catch((e) => setErr(toApiError(e).message));
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [kind, id, onClose]);
  const url = link ? `${window.location.origin}/share/${link.token}` : "";
  const copy = async () => {
    try { await navigator.clipboard.writeText(url); flash("Link copied"); } catch { flash("Select the link and copy it"); }
  };
  const revoke = async () => {
    if (!link) return;
    try { await revokeShare(link.token); flash("Link turned off"); onClose(); } catch (e) { flash(toApiError(e).message); }
  };
  return (
    <div className="overlay" onClick={onClose} role="presentation">
      <div className="dialog col" role="dialog" aria-modal="true" aria-labelledby="sh-title" onClick={(e) => e.stopPropagation()} style={{ gap: 14, maxWidth: 520 }}>
        <div className="spread"><h2 id="sh-title" style={{ fontSize: 20 }}>Share this {kind}</h2>
          <button ref={close} className="btn sm ghost" onClick={onClose} aria-label="Close"><Icon name="x" size={16} /></button></div>
        <p className="small mu">Anyone with the link can view this {kind} (video, numbers{kind === "delivery" ? ", drawings and comments" : ""}) but can&apos;t change anything or see the rest of your account.</p>
        {err && <p className="err small" role="alert">{err}</p>}
        {!link && !err && <div className="skel" style={{ height: 40 }} />}
        {link && (
          <>
            <div className="row" style={{ gap: 8, flexWrap: "nowrap" }}>
              <input className="input mono" readOnly value={url} aria-label="Share link" onFocus={(e) => e.currentTarget.select()} style={{ flex: 1, minWidth: 0 }} />
              <button className="btn primary" onClick={copy}><Icon name="share" size={16} />Copy</button>
            </div>
            <div className="spread"><span className="xs mu">Viewed {link.views} {link.views === 1 ? "time" : "times"}</span>
              <button className="btn sm ghost" onClick={revoke}>Turn off link</button></div>
          </>
        )}
        {extra}
      </div>
    </div>
  );
}
