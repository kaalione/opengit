/**
 * The verdict panel — interprets cost attribution and overfitting/sample
 * flags. An OOS-failed or low-N strategy can NEVER show a green verdict,
 * no matter how good the numbers look.
 */
import type { WalkForwardPayload } from "@/lib/api";
import { StatusFlag, type StatusKind } from "./StatusFlag";

function overallKind(wf: WalkForwardPayload): {
  kind: StatusKind;
  label: string;
} {
  const net = wf.oos.net;
  const gross = net.sum_trade_gross;
  const netSum = net.sum_trade_net;
  if (net.low_sample)
    return { kind: "warning", label: "N too small to trust — no verdict" };
  if (wf.overfit_flag)
    return { kind: "critical", label: "Likely overfit — no green verdict" };
  if (wf.deflated && !wf.deflated.significant)
    return {
      kind: "serious",
      label: "Not significant after trial deflation",
    };
  if (gross !== null && gross <= 0)
    return { kind: "critical", label: "No edge — sizing won't fix it" };
  if (gross !== null && gross > 0 && netSum !== null && netSum <= 0)
    return {
      kind: "serious",
      label: "Edge eaten by costs (fees/slippage exceed gross)",
    };
  if (netSum !== null && netSum > 0)
    return { kind: "good", label: "OOS net positive on this history" };
  return { kind: "warning", label: "Inconclusive" };
}

export function VerdictPanel({ wf }: { wf: WalkForwardPayload }) {
  const { kind, label } = overallKind(wf);
  const net = wf.oos.net;
  const feePct =
    net.sum_trade_gross && net.sum_trade_gross > 0
      ? (net.total_fees + net.total_slippage) / net.sum_trade_gross
      : null;
  return (
    <div className="panel">
      <h2>Verdict — out-of-sample headline</h2>
      <p>
        <StatusFlag kind={kind}>{label}</StatusFlag>
      </p>
      <ul style={{ margin: 0, paddingLeft: "1.2rem" }}>
        {wf.verdict.map((v, i) => (
          <li key={i} className="secondary">
            {v}
          </li>
        ))}
        {kind === "serious" &&
          net.sum_trade_gross !== null &&
          net.sum_trade_gross > 0 &&
          net.sum_trade_net !== null &&
          net.sum_trade_net <= 0 && (
            <li className="secondary">
              Hypothesis (validate live, not a conclusion): larger trade size
              would dilute fixed-ish costs, but bigger size also means more
              market impact and slippage, which the current model captures
              only if size-dependent slippage is enabled.
            </li>
          )}
      </ul>
      {feePct !== null && (
        <p style={{ fontSize: "1.05rem", marginBottom: 0 }}>
          Costs consumed{" "}
          <strong style={{ fontVariantNumeric: "tabular-nums" }}>
            {(feePct * 100).toFixed(1)}%
          </strong>{" "}
          of gross trade P&L (fees + slippage).
        </p>
      )}
    </div>
  );
}
