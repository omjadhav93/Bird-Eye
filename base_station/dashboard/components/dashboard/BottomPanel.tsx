import type { FleetItem, MetricItem } from "./types";

interface BottomPanelProps {
  fleet: FleetItem[];
  metrics: MetricItem[];
}

export function BottomPanel({ fleet, metrics }: BottomPanelProps) {
  return (
    <section className="2xl:col-span-2 overflow-hidden rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--card)]">
      <div className="grid h-full grid-cols-1 xl:grid-cols-[2fr_3.5fr_2.5fr]">
        <article className="flex flex-col border-r border-[var(--border)] p-4">
          <h3 className="mb-4 text-xs font-bold tracking-[0.08em] text-[var(--muted-foreground)]">
            COMMAND &amp; CONTROL
          </h3>
          <div className="mb-6 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <button className="rounded-[var(--radius-sm)] border border-[var(--primary)] bg-[var(--primary)] px-3 py-2 text-xs font-semibold text-[var(--primary-foreground)]">
              START TRACKING
            </button>
            <button className="rounded-[var(--radius-sm)] border border-[var(--border)] px-3 py-2 text-xs font-semibold">
              RETURN TO BASE
            </button>
            <button className="rounded-[var(--radius-sm)] border border-[var(--border)] px-3 py-2 text-xs font-semibold">
              FORMATION: DELTA
            </button>
            <button className="rounded-[var(--radius-sm)] border border-[var(--border)] px-3 py-2 text-xs font-semibold">
              ASSIGN TARGET
            </button>
          </div>
          <div className="mt-auto flex items-center justify-between rounded-[var(--radius-sm)] border border-[var(--border)] bg-black/20 px-4 py-3">
            <span className="text-[11px] font-bold tracking-[0.05em] text-[var(--muted-foreground)]">
              AUTONOMOUS AI
            </span>
            <button
              type="button"
              aria-label="Mode toggle"
              aria-pressed
              className="relative h-6 w-12 rounded-full bg-[var(--primary)]"
            >
              <span className="absolute right-[3px] top-[3px] h-[18px] w-[18px] rounded-full bg-[var(--primary-foreground)]" />
            </button>
            <span className="text-[11px] font-bold tracking-[0.05em]">MANUAL</span>
          </div>
        </article>

        <article className="flex flex-col border-r border-[var(--border)] p-4">
          <h3 className="mb-4 text-xs font-bold tracking-[0.08em] text-[var(--muted-foreground)]">
            FLEET STATUS
          </h3>
          <div className="space-y-1 overflow-auto">
            <div className="mb-1 grid grid-cols-[1.5fr_1.5fr_2fr_1.5fr_1.5fr] border-b border-[var(--border)] px-3 pb-2">
              {["ID", "ROLE", "BATTERY", "SIGNAL", "STATUS"].map((head) => (
                <span
                  key={head}
                  className="text-[10px] font-bold tracking-[0.05em] text-[var(--muted-foreground)]"
                >
                  {head}
                </span>
              ))}
            </div>
            {fleet.map((bird) => (
              <div
                key={bird.id}
                className="grid grid-cols-[1.5fr_1.5fr_2fr_1.5fr_1.5fr] items-center rounded-[var(--radius-sm)] bg-black/10 px-3 py-2"
              >
                <span className="text-xs font-semibold text-[var(--primary)]">
                  {bird.id}
                </span>
                <span className="text-xs">{bird.role}</span>
                <span className="flex items-center gap-2 text-xs">
                  <span className="h-1.5 w-10 overflow-hidden rounded bg-[var(--muted)]">
                    <span
                      className={`block h-full ${
                        bird.battery < 30 ? "bg-[var(--warning)]" : "bg-[var(--success)]"
                      }`}
                      style={{ width: `${bird.battery}%` }}
                    />
                  </span>
                  {bird.battery}%
                </span>
                <span className="text-xs">{bird.signal}</span>
                <span className="text-xs font-semibold text-[var(--success)]">
                  ONLINE
                </span>
              </div>
            ))}
          </div>
        </article>

        <article className="p-4">
          <h3 className="mb-4 text-xs font-bold tracking-[0.08em] text-[var(--muted-foreground)]">
            UPLINK METRICS
          </h3>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {metrics.map((metric) => (
              <div
                key={metric.label}
                className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-black/20 p-3"
              >
                <p className="text-[10px] font-bold tracking-[0.05em] text-[var(--muted-foreground)]">
                  {metric.label}
                </p>
                <p
                  className={`text-lg font-semibold ${
                    metric.ok ? "text-[var(--success)]" : ""
                  }`}
                >
                  {metric.value}
                </p>
              </div>
            ))}
            <div className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-black/20 p-3 sm:col-span-2">
              <p className="text-[10px] font-bold tracking-[0.05em] text-[var(--muted-foreground)]">
                BANDWIDTH
              </p>
              <p className="text-lg font-semibold">1.2 Gbps</p>
              <svg viewBox="0 0 140 20" className="mt-2 h-5 w-full" aria-hidden="true">
                <polyline
                  points="0,15 20,10 40,18 60,5 80,12 100,2 120,10 140,8"
                  fill="none"
                  stroke="var(--primary)"
                  strokeWidth="2"
                />
              </svg>
            </div>
          </div>
        </article>
      </div>
    </section>
  );
}
