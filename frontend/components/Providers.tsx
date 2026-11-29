"use client";
import { SettingsProvider } from "@/lib/settings";
import { ToastProvider } from "@/components/Toast";
import { TooltipProvider } from "@/components/Tooltip";
import { AskProvider } from "@/lib/askContext";
import { ServiceWorker } from "@/components/ServiceWorker";

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <SettingsProvider>
      <ToastProvider>
        <TooltipProvider><AskProvider>{children}<ServiceWorker /></AskProvider></TooltipProvider>
      </ToastProvider>
    </SettingsProvider>
  );
}
