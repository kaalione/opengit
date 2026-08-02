/** Net vs gross metric columns — backend numbers verbatim, n/a stays n/a. */
import type { MetricsPayload } from "@/lib/api";

const pct = (v: number | null) =>
  v === null ? "n/a" : `${(v * 100).toFixed(2)}%`;
const num = (v: number | "inf" | null) =>
  v === null ? "n/a" : v === "inf" ? "∞ (no losing trades)" : v.toFixed(3);

export function MetricsGrid({
  net,
  gross,
}: {
  net: MetricsPayload;
  gross: MetricsPayload;
}) {
  const rows: [string, (m: MetricsPayload) => string][] = [
    ["CAGR", (m) => pct(m.cagr)],
    ["Sharpe", (m) => num(m.sharpe)],
    ["Sortino", (m) => num(m.sortino)],
    ["Max drawdown", (m) => pct(m.max_drawdown)],
    [
      "Avg DD recovery",
      (m) =>
        (m.avg_recovery_bars === null
          ? "n/a (no completed recoveries)"
          : `${m.avg_recovery_bars.toFixed(1)} bars`) +
        (m.in_open_drawdown ? " — currently in drawdown" : ""),
    ],
    ["Win rate", (m) => pct(m.win_rate)],
    ["Profit factor", (m) => num(m.profit_factor)],
    ["Exposure", (m) => pct(m.exposure)],
    ["Total return", (m) => pct(m.total_return)],
    [
      "Closed trades",
      (m) =>
        `${m.n_closed_trades}` +
        (m.n_open_trades ? ` (+${m.n_open_trades} open)` : ""),
    ],
    ["Total fees", (m) => m.total_fees.toFixed(2)],
    ["Total slippage", (m) => m.total_slippage.toFixed(2)],
  ];
  return (
    <div className="panel">
      <h2>Metrics</h2>
      <p className="muted" style={{ marginTop: 0 }}>
        Risk-free rate: {(net.risk_free_rate * 100).toFixed(2)}% annual (stated
        assumption). Annualization: {net.periods_per_year} periods/year (from
        provider/timeframe).
      </p>
      <table className="data">
        <thead>
          <tr>
            <th>Metric</th>
            <th>NET (headline — after costs)</th>
            <th>GROSS (zero-cost baseline, not real)</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, f]) => (
            <tr key={label}>
              <td className="secondary">{label}</td>
              <td>{f(net)}</td>
              <td className="muted">{f(gross)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
