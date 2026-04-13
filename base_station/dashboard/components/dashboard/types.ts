export type AlertLevel = "high" | "med" | "info";

export interface AlertItem {
  time: string;
  type: string;
  desc: string;
  level: AlertLevel;
}

export interface FleetItem {
  id: string;
  role: string;
  battery: number;
  signal: string;
}

export interface MetricItem {
  label: string;
  value: string;
  ok?: boolean;
}

export interface FeedItem {
  src: string;
  label: string;
  status: string;
  focused?: boolean;
  centerMessage?: string;
}
