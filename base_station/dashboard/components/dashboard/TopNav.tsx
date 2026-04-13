export function TopNav() {
  return (
    <header className="flex h-16 items-center justify-between border-b border-[var(--border)] bg-[var(--card)] px-4 md:px-6">
      <div className="flex items-center gap-3">
        <span className="text-[var(--primary)]">◎</span>
        <span className="text-sm font-bold tracking-[0.18em] md:text-lg">
          AVIAN-IX OP-CENTER
        </span>
      </div>
      <div className="hidden items-center gap-6 xl:flex">
        <div className="flex overflow-hidden rounded-[var(--radius-sm)] border border-[var(--border)]">
          <span className="bg-[var(--muted)] px-2 py-1 text-[11px] font-semibold text-[var(--muted-foreground)]">
            MISSION
          </span>
          <span className="px-3 py-1 text-xs font-semibold">SILENT WING</span>
        </div>
        <div className="flex items-center gap-2 text-xs font-semibold tracking-[0.08em] text-[var(--success)]">
          <span className="h-2 w-2 rounded-full bg-[var(--success)] shadow-[0_0_8px_var(--success)]" />
          SYSTEM ACTIVE
        </div>
        <div className="flex w-[200px] items-center gap-3">
          <span className="text-[11px] font-semibold tracking-[0.08em] text-[var(--muted-foreground)]">
            THREAT LEVEL
          </span>
          <div className="relative h-1.5 flex-1 overflow-hidden rounded bg-[var(--muted)]">
            <div className="absolute inset-y-0 left-0 w-[65%] bg-[var(--warning)] shadow-[0_0_6px_var(--warning)]" />
            <span className="absolute inset-y-0 left-1/4 w-px bg-[var(--background)]" />
            <span className="absolute inset-y-0 left-1/2 w-px bg-[var(--background)]" />
            <span className="absolute inset-y-0 left-3/4 w-px bg-[var(--background)]" />
          </div>
        </div>
      </div>
      <div className="text-sm font-semibold tracking-[0.08em] text-[var(--primary)]">
        14:42:09Z
      </div>
    </header>
  );
}
