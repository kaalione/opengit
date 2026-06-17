// Thin client for the Python backend.
//
// DESIGN RULE: the frontend NEVER recomputes metrics. Every number rendered in
// the UI is produced by the backend and passed through verbatim, so the
// dashboard and any CLI output can never diverge. This module therefore only
// fetches already-computed results — it contains no financial math.

const BACKEND_URL =
  process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000";

// Mirrors the backend's Metrics / report payload. Kept as a pass-through type:
// if the backend adds a field, surface it — do not derive it here.
export interface BacktestReport {
  symbol: string;
  timeframe: string;
  strategy_name: string;
  // Cost attribution — the dashboard's headline.
  gross_pnl: number;
  total_fees: number;
  total_slippage: number;
  net_pnl: number;
  // Honesty flags computed by the backend.
  is_significant: boolean;
  verdict_level: string;
  verdict_headline: string;
  // ...plus the full metric set; intentionally read straight from the backend.
  [key: string]: unknown;
}

export async function fetchReport(path: string): Promise<BacktestReport> {
  const res = await fetch(`${BACKEND_URL}${path}`, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Backend error ${res.status}: ${await res.text()}`);
  }
  return (await res.json()) as BacktestReport;
}
