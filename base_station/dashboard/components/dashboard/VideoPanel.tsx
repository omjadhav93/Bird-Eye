"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { FeedItem } from "./types";

interface VideoPanelProps {
  feeds: FeedItem[];
}

export function VideoPanel({ feeds }: VideoPanelProps) {
  const [liveFrames, setLiveFrames] = useState<Record<string, string>>({});
  const [liveStatus, setLiveStatus] = useState<Record<string, string>>({});
  const [connectionState, setConnectionState] = useState("DISCONNECTED");
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    let disposed = false;
    let socket: WebSocket | null = null;

    const clearReconnect = () => {
      if (reconnectTimerRef.current) {
        clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
    };

    const connect = () => {
      if (disposed) {
        return;
      }

      setConnectionState("CONNECTING");
      socket = new WebSocket("ws://127.0.0.1:8765/ws/live");

      socket.onopen = () => {
        if (disposed) {
          return;
        }
        setConnectionState("ONLINE");
      };

      socket.onmessage = (event) => {
        try {
          const payload = JSON.parse(event.data as string) as {
            type?: string;
            birdId?: string;
            status?: string;
            jpegBase64?: string;
          };

          if (payload.type !== "frame" || !payload.birdId || !payload.jpegBase64) {
            return;
          }

          setLiveFrames((prev) => ({
            ...prev,
            [payload.birdId!]: `data:image/jpeg;base64,${payload.jpegBase64}`,
          }));
          setLiveStatus((prev) => ({
            ...prev,
            [payload.birdId!]: payload.status ?? "ONLINE",
          }));
        } catch {
          // Ignore malformed messages to keep stream resilient.
        }
      };

      socket.onclose = () => {
        if (disposed) {
          return;
        }
        setConnectionState("RECONNECTING");
        clearReconnect();
        reconnectTimerRef.current = setTimeout(connect, 2000);
      };

      socket.onerror = () => {
        socket?.close();
      };
    };

    connect();

    return () => {
      disposed = true;
      clearReconnect();
      socket?.close();
    };
  }, []);

  const mergedFeeds = useMemo(() => {
    const staticFeeds = feeds.map((feed) => ({
      ...feed,
      src: liveFrames[feed.label] ?? feed.src,
      status: liveStatus[feed.label] ?? feed.status,
    }));
    const dynamicFeeds = Object.keys(liveFrames).map((birdId) => ({
      src: liveFrames[birdId],
      label: birdId,
      status: liveStatus[birdId] ?? "ONLINE",
      focused: false,
    }));
    const knownLabels = new Set(staticFeeds.map((f) => f.label));

    return [...staticFeeds, ...dynamicFeeds.filter((feed) => !knownLabels.has(feed.label))];
  }, [feeds, liveFrames, liveStatus]);

  return (
    <section className="overflow-hidden rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--card)]">
      <div className="flex items-center justify-between border-b border-[var(--border)] bg-white/[0.02] px-4 py-3">
        <h2 className="text-xs font-semibold tracking-[0.08em] text-[var(--muted-foreground)]">
          LIVE SURVEILLANCE FEED
        </h2>
        <span className="rounded border border-[var(--border)] px-2 py-1 text-[10px] font-semibold text-[var(--primary)]">
          WS: {connectionState}
        </span>
      </div>
      <div className="grid grid-cols-1 gap-2 bg-[var(--background)] p-2 md:grid-cols-2">
        {mergedFeeds.map((feed) => (
          <article
            key={feed.label}
            className={`relative overflow-hidden rounded-[var(--radius-sm)] border bg-black ${
              feed.focused ? "border-[var(--success)]" : "border-[var(--border)]"
            }`}
          >
            <img
              src={feed.src}
              alt={`${feed.label} video feed`}
              className="h-full min-h-[190px] w-full object-cover opacity-[0.85]"
            />
            <div className="pointer-events-none absolute inset-0 p-3">
              <div className="flex justify-between">
                <span className="rounded-[var(--radius-sm)] border border-[var(--border)] bg-black/70 px-2 py-1 text-[11px] font-semibold">
                  {feed.label}
                </span>
                <span className="rounded-[var(--radius-sm)] border border-[var(--destructive)] bg-black/70 px-2 py-1 text-[11px] font-bold text-[var(--destructive)]">
                  {feed.status}
                </span>
              </div>
              {feed.centerMessage && (
                <div className="absolute inset-0 flex items-center justify-center">
                  <span className="rounded-[var(--radius-sm)] border border-[var(--primary)] bg-black/80 px-4 py-2 text-sm font-semibold tracking-[0.12em] text-[var(--primary)]">
                    {feed.centerMessage}
                  </span>
                </div>
              )}
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}
