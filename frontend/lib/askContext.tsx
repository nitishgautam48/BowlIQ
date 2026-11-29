"use client";
/* What the user is looking at, so Ask can retrieve that session or delivery first. Pages call useAskPage(...). */
import { createContext, useContext, useEffect, useState } from "react";

export interface AskPage { session_id?: string; analysis_id?: string; label?: string }
interface Ctx { page: AskPage; setPage: (p: AskPage) => void; open: boolean; setOpen: (o: boolean) => void }
const AskCtx = createContext<Ctx>({ page: {}, setPage: () => {}, open: false, setOpen: () => {} });

export function AskProvider({ children }: { children: React.ReactNode }) {
  const [page, setPage] = useState<AskPage>({});
  const [open, setOpen] = useState(false);
  return <AskCtx.Provider value={{ page, setPage, open, setOpen }}>{children}</AskCtx.Provider>;
}

export const useAsk = () => useContext(AskCtx);

export function useAskPage(p: AskPage) {
  const { setPage } = useAsk();
  const key = `${p.session_id ?? ""}|${p.analysis_id ?? ""}|${p.label ?? ""}`;
  useEffect(() => {
    setPage(p);
    return () => setPage({});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, setPage]);
}
