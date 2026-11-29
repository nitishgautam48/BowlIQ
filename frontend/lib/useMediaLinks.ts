"use client";
import { useEffect, useState } from "react";
import { getLinks } from "@/lib/api";

/** Signed query string for an analysis's media URLs, refreshed before it expires. */
export function useMediaLinks(id: string | null | undefined): string | null {
  const [q, setQ] = useState<string | null>(null);
  useEffect(() => {
    if (!id) return;
    let alive = true;
    let timer: ReturnType<typeof setTimeout>;
    const load = () =>
      getLinks(id)
        .then((l) => {
          if (!alive) return;
          setQ(l.query);
          const ms = Math.max(60_000, (l.expires_at - 300) * 1000 - Date.now());
          timer = setTimeout(load, ms);
        })
        .catch(() => alive && setQ(null));
    load();
    return () => { alive = false; clearTimeout(timer); };
  }, [id]);
  return q;
}

/** Signed queries for several analyses at once (e.g. best/worst ball frames in a session report). */
export function useLinksMap(ids: string[]): Record<string, string> {
  const [m, setM] = useState<Record<string, string>>({});
  const key = [...new Set(ids)].sort().join(",");
  useEffect(() => {
    if (!key) return;
    let alive = true;
    const want = key.split(",");
    Promise.all(want.map((id) => getLinks(id).then((l) => [id, l.query] as const).catch(() => null))).then((rs) => {
      if (alive) setM(Object.fromEntries(rs.filter((r): r is readonly [string, string] => !!r)));
    });
    return () => { alive = false; };
  }, [key]);
  return m;
}
