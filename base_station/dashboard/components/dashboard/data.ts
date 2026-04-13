import type { AlertItem, FeedItem, FleetItem, MetricItem } from "./types";

export const feeds: FeedItem[] = [
  {
    src: "https://storage.googleapis.com/banani-generated-images/generated-images/df81dcb1-2fd4-43dd-8732-1de08d8ecdfa.jpg",
    label: "BIRD-01",
    status: "TRACKING",
    focused: true,
  },
  {
    src: "https://storage.googleapis.com/banani-generated-images/generated-images/2450f176-add6-478d-8eda-fe0952e4d0aa.jpg",
    label: "BIRD-02",
    status: "TRACKING",
  },
  {
    src: "https://storage.googleapis.com/banani-generated-images/generated-images/f18ed42d-87e4-430d-8b60-d32d89498ed6.jpg",
    label: "BIRD-03",
    status: "IDLE / PATROL",
  },
  {
    src: "https://storage.googleapis.com/banani-generated-images/generated-images/3a8e6286-0582-4d40-8913-33e88949bd39.jpg",
    label: "BIRD-04",
    status: "STATIONARY",
    centerMessage: "RELAY MODE ACTIVE",
  },
];

export const alerts: AlertItem[] = [
  {
    time: "14:41:02Z",
    type: "[THREAT]",
    desc: "Vehicle detected by Bird-2 (Confidence 91%)",
    level: "high",
  },
  {
    time: "14:38:15Z",
    type: "[WARN]",
    desc: "Suspicious movement detected in Sector 4",
    level: "med",
  },
  {
    time: "14:35:00Z",
    type: "[INFO]",
    desc: "Bird-4 repositioned for relay network stability",
    level: "info",
  },
  {
    time: "14:30:22Z",
    type: "[THREAT]",
    desc: "Target-A identified by Bird-1 (Confidence 94%)",
    level: "high",
  },
  {
    time: "14:28:10Z",
    type: "[INFO]",
    desc: "Formation Delta engaged successfully",
    level: "info",
  },
];

export const fleet: FleetItem[] = [
  { id: "BIRD-01", role: "Scout", battery: 87, signal: "-42 dBm" },
  { id: "BIRD-02", role: "Tracker", battery: 65, signal: "-55 dBm" },
  { id: "BIRD-03", role: "Scout", battery: 92, signal: "-48 dBm" },
  { id: "BIRD-04", role: "Relay", battery: 24, signal: "-31 dBm" },
];

export const metrics: MetricItem[] = [
  { label: "AVG LATENCY", value: "14 ms", ok: true },
  { label: "PACKET LOSS", value: "0.02%", ok: true },
  { label: "ACTIVE NODES", value: "4 / 4" },
];
