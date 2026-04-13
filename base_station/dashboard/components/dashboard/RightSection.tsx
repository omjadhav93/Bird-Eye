"use client";

import dynamic from "next/dynamic";
import type { AlertItem } from "./types";

// Leaflet touches `window` at import-time – must be loaded client-side only.
const SwarmMap = dynamic(
  () => import("./SwarmMap").then((m) => m.SwarmMap),
  { ssr: false, loading: () => <div className="flex-1 animate-pulse bg-black/40" /> }
);

interface RightSectionProps {
  alerts: AlertItem[];
}

export function RightSection({ alerts }: RightSectionProps) {
  return (
    <section className="flex flex-col gap-4">
      {/* ── SWARM TOPOLOGY MAP ───────────────────────────────────────── */}
      <article className="flex min-h-[280px] flex-1 flex-col overflow-hidden rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--card)]">
        <div className="flex items-center justify-between border-b border-[var(--border)] bg-white/[0.02] px-4 py-3">
          <h2 className="text-xs font-semibold tracking-[0.08em] text-[var(--muted-foreground)]">
            SWARM TOPOLOGY
          </h2>
          <span className="text-[11px] text-[var(--muted-foreground)]">
            LAT 34.0522 N / LNG 118.2437 W
          </span>
        </div>

        {/* Map fills the remaining height of the card */}
        <div className="relative min-h-[230px] flex-1 overflow-hidden">
          <SwarmMap />

          {/* Legend */}
          <div className="pointer-events-none absolute bottom-2 left-2 z-[400] flex flex-col gap-1 rounded bg-black/60 px-2 py-1.5 text-[10px] backdrop-blur-sm">
            {(["online", "warning", "offline", "base"] as const).map((s) => (
              <span key={s} className="flex items-center gap-1.5 font-semibold uppercase tracking-wider">
                <span
                  style={{
                    background: {
                      online:  "var(--success,  #22c55e)",
                      warning: "var(--warning,  #eab308)",
                      offline: "var(--destructive,#dc2626)",
                      base:    "var(--primary,  #6366f1)",
                    }[s],
                    width: 8,
                    height: 8,
                    borderRadius: "50%",
                    display: "inline-block",
                  }}
                />
                {s}
              </span>
            ))}
          </div>
        </div>
      </article>

      {/* ── AI EVENT LOG ─────────────────────────────────────────────── */}
      <article className="flex min-h-[220px] flex-1 flex-col overflow-hidden rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--card)]">
        <div className="border-b border-[var(--border)] bg-white/[0.02] px-4 py-3">
          <h2 className="text-xs font-semibold tracking-[0.08em] text-[var(--muted-foreground)]">
            AI EVENT LOG
          </h2>
        </div>
        <div className="flex flex-1 flex-col gap-2 overflow-auto px-4 py-2">
          {alerts.map((alert) => (
            <div
              key={`${alert.time}-${alert.type}`}
              className={`flex items-start gap-3 rounded-r-[var(--radius-sm)] border-l-[3px] p-3 ${
                alert.level === "high"
                  ? "border-[var(--destructive)] bg-[linear-gradient(90deg,rgba(220,38,38,0.1)_0%,transparent_100%)]"
                  : alert.level === "med"
                    ? "border-[var(--warning)] bg-[linear-gradient(90deg,rgba(234,179,8,0.1)_0%,transparent_100%)]"
                    : "border-[var(--success)] bg-black/20"
              }`}
            >
              <span className="pt-0.5 text-[11px] font-semibold text-[var(--muted-foreground)]">
                {alert.time}
              </span>
              <div>
                <p
                  className={`text-[11px] font-bold tracking-[0.04em] ${
                    alert.level === "high"
                      ? "text-[var(--destructive)]"
                      : alert.level === "med"
                        ? "text-[var(--warning)]"
                        : "text-[var(--success)]"
                  }`}
                >
                  {alert.type}
                </p>
                <p className="text-[13px]">{alert.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </article>
    </section>
  );
}
