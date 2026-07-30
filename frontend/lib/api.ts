/**
 * Typed contract with the Python backend.
 *
 * ARCHITECTURAL RULE: the frontend NEVER recomputes metrics. Every number
 * shown in the dashboard comes verbatim from the backend, so the dashboard
 * and CLI output can never diverge. If a number is null here, the backend
 * declared it "not computable" — display it as such, never substitute.
 *
 * The dashboard itself ships in a later phase; these types mirror the
 * backend's BacktestResult/Metrics so the wire format is settled now.
 */

export interface MetricsPayload {
  label: "net" | "gross";
  cagr: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown: number;
  avg_recovery_bars: number | null;
  in_open_drawdown: boolean;
  win_rate: number | null;
  profit_factor: number | null;
  exposure: number;
  n_closed_trades: number;
  n_open_trades: number;
  total_return: number;
  total_fees: number;
  total_slippage: number;
  risk_free_rate: number;
  periods_per_year: number;
  min_trades_threshold: number;
  low_sample: boolean;
}

export interface TradeRow {
  entry_time: string;
  exit_time: string | null;
  size: number;
  gross_pnl: number;
  fees: number;
  slippage_cost: number;
  net_pnl: number;
  status: "closed" | "open";
}

export interface BacktestResultPayload {
  provenance: {
    provider: string;
    symbol: string;
    timeframe: string;
    asset_class: string;
    adjustment: string;
    cache: string;
    bars: number;
    start: string;
    end: string;
    periods_per_year: number;
  };
  strategy: string;
  execution_rule: string;
  cost_model: string;
  risk_free_rate: number;
  init_cash: number;
  net: MetricsPayload;
  gross: MetricsPayload;
  trades: TradeRow[];
  verdict: string[];
  disclaimer: string;
}

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";
