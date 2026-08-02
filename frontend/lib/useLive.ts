"use client";

/**
 * Live advisory feed: WebSocket push with honest fallback. If the socket
 * can't connect, fall back to REST polling; if that fails too, report
 * "disconnected" — never show stale data as live.
 */

import { useEffect, useRef, useState } from "react";
import { API_BASE, WS_BASE, type AdvisoryPayload } from "./api";

export function useLive() {
  const [payload, setPayload] = useState<AdvisoryPayload | null>(null);
  const [connection, setConnection] = useState<
    "live" | "polling" | "disconnected"
  >("disconnected");
  const wsRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    let pollTimer: ReturnType<typeof setInterval> | null = null;
    let closed = false;

    const poll = async () => {
      try {
        const resp = await fetch(`${API_BASE}/api/advisory`);
        if (!resp.ok) throw new Error(resp.statusText);
        setPayload(await resp.json());
        setConnection((c) => (c === "live" ? c : "polling"));
      } catch {
        setConnection("disconnected");
      }
    };

    try {
      const ws = new WebSocket(`${WS_BASE}/ws/live`);
      wsRef.current = ws;
      ws.onopen = () => {
        setConnection("live");
        ws.send("ping");
      };
      ws.onmessage = (ev) => {
        try {
          setPayload(JSON.parse(ev.data));
          setConnection("live");
        } catch {
          /* malformed frame: ignore, do not fabricate */
        }
      };
      ws.onclose = () => {
        if (!closed) setConnection("disconnected");
      };
      ws.onerror = () => ws.close();
    } catch {
      setConnection("disconnected");
    }

    // Poll as belt-and-braces (also the initial load before first push).
    poll();
    pollTimer = setInterval(() => {
      if (wsRef.current?.readyState !== WebSocket.OPEN) poll();
    }, 10_000);

    return () => {
      closed = true;
      wsRef.current?.close();
      if (pollTimer) clearInterval(pollTimer);
    };
  }, []);

  return { payload, connection };
}
