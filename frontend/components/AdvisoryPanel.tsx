/**
 * Live advisory: signal STATE readouts — never recommendations. Each item
 * shows honest freshness: crypto can be LIVE; Tiingo stocks are EOD-capped;
 * fetch failures are STALE (no fabricated signal).
 */
import type { AdvisoryItem } from "@/lib/api";
import { StatusFlag, type StatusKind } from "./StatusFlag";

const STATUS_KIND: Record<AdvisoryItem["status"], StatusKind> = {
  LIVE: "good",
  EOD: "warning",
  STALE: "critical",
};

export function AdvisoryPanel({
  items,
  updatedAt,
  connection,
}: {
  items: AdvisoryItem[];
  updatedAt: string | null;
  connection: "live" | "polling" | "disconnected";
}) {
  return (
    <div className="panel">
      <h2>
        Live advisory — state readouts, never recommendations
        <span className="muted" style={{ float: "right", fontWeight: 400 }}>
          {connection === "live"
            ? "WebSocket connected"
            : connection === "polling"
              ? "polling (WebSocket unavailable)"
              : "backend unreachable"}
          {updatedAt ? ` · last updated ${updatedAt.slice(11, 19)} UTC` : ""}
        </span>
      </h2>
      {items.length === 0 && (
        <p className="muted">
          No advisory items — backend not reachable or watchlist empty.
          Nothing is shown rather than something made up.
        </p>
      )}
      {items.map((it, i) => (
        <div
          key={i}
          style={{
            borderTop: i ? "1px solid var(--grid)" : "none",
            padding: "0.5rem 0",
          }}
        >
          <div style={{ display: "flex", gap: "0.75rem", alignItems: "center" }}>
            <StatusFlag kind={STATUS_KIND[it.status]}>{it.status}</StatusFlag>
            <strong>
              {it.symbol} · {it.timeframe} · {it.strategy}
            </strong>
            {it.signal && (
              <span
                className="statusflag"
                style={{
                  borderColor:
                    it.signal.state === "long"
                      ? "var(--series-1)"
                      : "var(--baseline)",
                }}
              >
                {it.signal.state === "long" ? "state: LONG" : "state: FLAT"}
                {it.signal.since ? ` since ${it.signal.since.slice(0, 10)}` : ""}
              </span>
            )}
          </div>
          <div className="secondary" style={{ marginTop: 2 }}>
            {it.signal ? it.signal.detail : "no signal computed"}
          </div>
          <div className="muted" style={{ fontSize: 12 }}>
            {it.freshness}
            {it.last_bar ? ` · last closed bar ${it.last_bar.slice(0, 10)}` : ""}
          </div>
        </div>
      ))}
      <p className="muted" style={{ fontSize: 12, marginBottom: 0 }}>
        A signal is never shown naked: pair it with the backtested OOS edge
        (verdict panel) and the live-vs-backtest gap (below) before acting.
        You make the call.
      </p>
    </div>
  );
}
