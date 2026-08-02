/**
 * Typed contract with the Python backend.
 *
 * ARCHITECTURAL RULE: the frontend NEVER recomputes metrics. Every number and
 * every plotted series (equity, drawdown) comes verbatim from the backend, so
 * the dashboard and CLI output can never diverge. `null` means the backend
 * declared a value "not computable" — display it as such, never substitute.
 */

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";
export const WS_BASE = API_BASE.replace(/^http/, "ws");

export interface MetricsPayload {
  label: "net" | "gross";
  cagr: number | null;
  sharpe: number | null;
  sortino: number | null;
  max_drawdown: number;
  avg_recovery_bars: number | null;
  in_open_drawdown: boolean;
  win_rate: number | null;
  profit_factor: number | "inf" | null;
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
  sample_size_verdict: string;
  sum_trade_gross: number | null;
  sum_trade_net: number | null;
}

export interface TradeRow {
  entry_time: string;
  exit_time: string | null;
  size: number;
  raw_entry_open: number;
  entry_fill: number;
  raw_exit_open: number | null;
  exit_fill: number | null;
  gross_pnl: number;
  fees: number;
  slippage_cost: number;
  net_pnl: number;
  status: "closed" | "open";
}

export type SeriesPoint = [string, number | null];

export interface BacktestPayload {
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
  equity_net: SeriesPoint[];
  equity_gross: SeriesPoint[];
  drawdown_net: SeriesPoint[];
  cost_drag_fraction_of_gross: number | null;
  verdict: string[];
  disclaimer: string;
  caveats?: string[];
}

export interface DeflatedPayload {
  sharpe_annualized: number;
  sharpe_per_period: number;
  n_trials: number;
  n_obs: number;
  var_sharpe_across_trials: number;
  expected_max_sharpe: number;
  dsr_probability: number;
  significant: boolean;
  description: string;
}

export interface WalkForwardPayload {
  best_params: Record<string, unknown>;
  is_fraction: number;
  is_range: string[];
  oos_range: string[];
  n_trials_this_run: number;
  n_trials_cumulative: number;
  divergence_threshold: number;
  overfit_flag: boolean;
  deflated: DeflatedPayload | null;
  verdict: string[];
  oos: BacktestPayload; // THE HEADLINE
  is_: BacktestPayload; // optimistic, labelled
  headline: "oos";
}

export interface AdvisoryItem {
  symbol: string;
  timeframe: string;
  strategy: string;
  params: Record<string, unknown>;
  provider: string;
  checked_at: string;
  status: "LIVE" | "EOD" | "STALE";
  freshness: string;
  last_bar?: string;
  signal: {
    state: "long" | "flat";
    since: string | null;
    detail: string;
    sentence: string;
  } | null;
  note?: string;
}

export interface AdvisoryPayload {
  updated_at: string;
  items: AdvisoryItem[];
  note: string;
  disclaimer: string;
}

export interface LiveReportPayload {
  summary: string[];
  n_trades: number;
  n_with_model: number;
  n_excluded_no_data: number;
  mean_realized_slippage: number | null;
  mean_modeled_slippage: number | null;
  mean_slippage_gap: number | null;
  share_exceeding_model: number | null;
  mean_fee_gap: number | null;
  total_cost_gap_amount: number | null;
  suggestion: string | null;
  data_errors: Record<string, string>;
  disclaimer: string;
}

/** POST helper; backend refusals (422) surface verbatim as thrown Errors. */
export async function post<T>(path: string, body: unknown): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    const detail = await resp
      .json()
      .then((d) => d.detail ?? JSON.stringify(d))
      .catch(() => resp.statusText);
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return resp.json();
}

export async function get<T>(path: string): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`);
  if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText}`);
  return resp.json();
}
