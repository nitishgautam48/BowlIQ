"use client";
/* All sessions, newest first. */
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { AppShell } from "@/components/AppShell";
import { Empty, ErrorBox, SkeletonBlocks } from "@/components/Common";
import { Icon } from "@/components/Icons";
import { StatusChip, prettyDate } from "@/components/product/bits";
import { type ApiError, toApiError } from "@/lib/api";
import { type SessionRow, listSessions } from "@/lib/product";

export default function SessionsPage() {
  const [rows, setRows] = useState<SessionRow[] | null>(null);
  const [err, setErr] = useState<ApiError | null>(null);
  const [type, setType] = useState<"all" | "nets" | "match">("all");
  const load = useCallback(() => { setErr(null); listSessions().then(setRows).catch((e) => setErr(toApiError(e))); }, []);
  useEffect(load, [load]);
  const shown = (rows ?? []).filter((r) => type === "all" || r.type === type);
  return (
    <AppShell title="Sessions" actions={<Link href="/capture" className="btn sm primary" aria-label="New session"><Icon name="plus" size={16} /><span className="hide-sm">New session</span></Link>}>
      {err && <ErrorBox error={err} onRetry={load} />}
      {!rows && !err && <SkeletonBlocks blocks={[[12, 72], [12, 72], [12, 72], [12, 72]]} />}
      {rows && rows.length === 0 && (
        <Empty title="No sessions yet" body="A session is one nets or match spell: film it once and BowlIQ finds and measures every ball.">
          <Link href="/capture" className="btn primary">Start a session</Link>
        </Empty>
      )}
      {rows && rows.length > 0 && (
        <div className="col" style={{ gap: 12 }}>
          <div className="seg" role="group" aria-label="Filter sessions by type" style={{ alignSelf: "flex-start" }}>
            {(["all", "nets", "match"] as const).map((t) => (
              <button key={t} aria-pressed={type === t} onClick={() => setType(t)}>{t === "all" ? "All" : t === "nets" ? "Nets" : "Match"}</button>
            ))}
          </div>
          <ul className="col" style={{ gap: 8, listStyle: "none", margin: 0, padding: 0 }}>
            {shown.map((r) => (
              <li key={r.id}>
                <Link href={`/sessions/${r.id}`} className="card spread" style={{ color: "var(--tx)", padding: "14px 18px" }}>
                  <div className="col" style={{ gap: 2, minWidth: 0 }}>
                    <b>{prettyDate(r.date)} · {r.type === "match" ? "Match" : "Nets"}</b>
                    <span className="xs mu">
                      {r.deliveries ? `${r.deliveries} ${r.deliveries === 1 ? "ball" : "balls"}` : "No balls yet"}
                      {r.status === "processing" && r.deliveries ? ` · ${r.analysed} analysed` : ""}
                      {r.failed ? ` · ${r.failed} failed` : ""}
                      {r.notes ? ` · ${r.notes}` : ""}
                    </span>
                  </div>
                  <div className="row" style={{ gap: 10 }}><StatusChip s={r.status} /><Icon name="chev" size={16} color="var(--fa)" /></div>
                </Link>
              </li>
            ))}
            {!shown.length && <p className="small mu">No {type} sessions.</p>}
          </ul>
        </div>
      )}
    </AppShell>
  );
}
