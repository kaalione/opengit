"use client";

/** Per-strategy comparison, sortable by net OOS Sharpe / net return. */
import { useMemo, useState } from "react";
import type { WalkForwardPayload } from "@/lib/api";
import { StatusFlag } from "./StatusFlag";

type SortKey = "sharpe" | "ret";

export function ComparisonTable({ runs }: { runs: WalkForwardPayload[] }) {
  const [sortKey, setSortKey] = useState<SortKey>("sharpe");
  const sorted = useMemo(() => {
    const val = (wf: WalkForwardPayload) =>
      sortKey === "sharpe"
        ? (wf.oos.net.sharpe ?? -Infinity)
        : wf.oos.net.total_return;
    return [...runs].sort((a, b) => val(b) - val(a));
  }, [runs, sortKey]);

  if (runs.length === 0)
    return (
      <div className="panel">
        <h2>Strategy comparison (OOS, net)</h2>
        <p className="muted">Run walk-forwards to compare strategies here.</p>
      </div>
    );

  const pct = (v: number | null) =>
    v === null ? "n/a" : `${(v * 100).toFixed(1)}%`;
  return (
    <div className="panel" style={{ overflowX: "auto" }}>
      <h2>Strategy comparison (OOS, net) — this session</h2>
      <table className="data">
        <thead>
          <tr>
            <th>Strategy</th>
            <th>Symbol</th>
            <th onClick={() => setSortKey("sharpe")}>
              OOS net Sharpe {sortKey === "sharpe" ? "▾" : ""}
            </th>
            <th onClick={() => setSortKey("ret")}>
              OOS net return {sortKey === "ret" ? "▾" : ""}
            </th>
            <th>Deflated P[skill]</th>
            <th>Trades</th>
            <th>Flags</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((wf, i) => (
            <tr key={i}>
              <td>{wf.oos.strategy}</td>
              <td>{wf.oos.provenance.symbol}</td>
              <td>{wf.oos.net.sharpe === null ? "n/a" : wf.oos.net.sharpe.toFixed(3)}</td>
              <td>{pct(wf.oos.net.total_return)}</td>
              <td>
                {wf.deflated
                  ? `${(wf.deflated.dsr_probability * 100).toFixed(0)}% (N=${wf.deflated.n_trials})`
                  : "n/a"}
              </td>
              <td>{wf.oos.net.n_closed_trades}</td>
              <td style={{ textAlign: "left" }}>
                {wf.oos.net.low_sample && (
                  <StatusFlag kind="warning">low N</StatusFlag>
                )}{" "}
                {wf.overfit_flag && (
                  <StatusFlag kind="critical">overfit</StatusFlag>
                )}{" "}
                {wf.deflated && !wf.deflated.significant && (
                  <StatusFlag kind="serious">not significant</StatusFlag>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
