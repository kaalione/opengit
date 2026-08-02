/** Trade log: gross / fees / slippage / net per trade, always separated. */
import type { TradeRow } from "@/lib/api";

const money = (v: number | null) =>
  v === null ? "n/a" : v.toLocaleString(undefined, { maximumFractionDigits: 2 });

export function TradeTable({ trades }: { trades: TradeRow[] }) {
  if (trades.length === 0)
    return (
      <div className="panel">
        <h2>Backtest trade log</h2>
        <p className="muted">No trades in this run.</p>
      </div>
    );
  return (
    <div className="panel" style={{ overflowX: "auto" }}>
      <h2>Backtest trade log ({trades.length})</h2>
      <table className="data">
        <thead>
          <tr>
            <th>Entry</th>
            <th>Exit</th>
            <th>Size</th>
            <th>Gross P&L</th>
            <th>Fees</th>
            <th>Slippage</th>
            <th>Net P&L</th>
            <th>Status</th>
          </tr>
        </thead>
        <tbody>
          {trades.map((t, i) => (
            <tr key={i}>
              <td>{t.entry_time.slice(0, 10)}</td>
              <td>{t.exit_time ? t.exit_time.slice(0, 10) : "—"}</td>
              <td>{t.size.toFixed(6)}</td>
              <td>{money(t.gross_pnl)}</td>
              <td>{money(t.fees)}</td>
              <td>{money(t.slippage_cost)}</td>
              <td
                style={{
                  color:
                    t.net_pnl >= 0
                      ? "var(--delta-good-text)"
                      : "var(--status-critical)",
                }}
              >
                {money(t.net_pnl)}
              </td>
              <td className="muted">{t.status}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
