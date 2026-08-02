/**
 * COST ATTRIBUTION — the dashboard's top priority. Gross, fees, slippage,
 * net: always separated, always visible, same trade set decomposed.
 */
import type { MetricsPayload } from "@/lib/api";

function Money({ v }: { v: number | null }) {
  if (v === null) return <span className="muted">n/a</span>;
  return (
    <span style={{ fontVariantNumeric: "tabular-nums" }}>
      {v >= 0 ? "" : "−"}
      {Math.abs(v).toLocaleString(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })}
    </span>
  );
}

export function CostAttribution({ net }: { net: MetricsPayload }) {
  const rows: [string, number | null, string][] = [
    ["Gross trade P&L (before any costs)", net.sum_trade_gross, ""],
    ["Fees paid", net.total_fees === null ? null : -net.total_fees, ""],
    ["Slippage cost", net.total_slippage === null ? null : -net.total_slippage, ""],
    ["NET trade P&L (what actually hits the account)", net.sum_trade_net, "strong"],
  ];
  return (
    <div className="panel">
      <h2>Cost attribution (same trades, decomposed)</h2>
      <table className="data">
        <tbody>
          {rows.map(([label, v, cls]) => (
            <tr key={label}>
              <td className={cls ? "" : "secondary"}>
                {cls ? <strong>{label}</strong> : label}
              </td>
              <td>
                {cls ? (
                  <strong>
                    <Money v={v} />
                  </strong>
                ) : (
                  <Money v={v} />
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
