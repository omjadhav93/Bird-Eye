import { alerts, feeds, fleet, metrics } from "./data";
import { BottomPanel } from "./BottomPanel";
import { RightSection } from "./RightSection";
import { TopNav } from "./TopNav";
import { VideoPanel } from "./VideoPanel";

export function TacticalDashboard() {
  return (
    <div className="flex min-h-screen flex-col bg-[var(--background)] [font-variant-numeric:tabular-nums]">
      <TopNav />
      <main className="grid flex-1 grid-cols-1 gap-4 p-4 2xl:min-h-[800px] 2xl:grid-cols-[2fr_1.1fr] 2xl:grid-rows-[minmax(400px,1fr)_auto]">
        <VideoPanel feeds={feeds} />
        <RightSection alerts={alerts} />
        <BottomPanel fleet={fleet} metrics={metrics} />
      </main>
    </div>
  );
}
