"use client";

/** Live-vs-backtest: real fills vs modeled costs, plus the trade-entry form. */
import { useState } from "react";
import { post, type LiveReportPayload } from "@/lib/api";

export function LiveVsBacktest({
  report,
  onLogged,
}: {
  report: LiveReportPayload | null;
  onLogged: () => void;
}) {
  const [form, setForm] = useState({
    symbol: "BTC/USDT",
    side: "buy",
    size: "",
    intended_price: "",
    fill_price: "",
    fees: "",
  });
  const [msg, setMsg] = useState<string | null>(null);

  const submit = async () => {
    setMsg(null);
    try {
      await post("/api/live/trades", {
        symbol: form.symbol,
        side: form.side,
        size: parseFloat(form.size),
        intended_price: parseFloat(form.intended_price),
        fill_price: parseFloat(form.fill_price),
        fees: parseFloat(form.fees),
      });
      setMsg("Logged.");
      onLogged();
    } catch (e) {
      setMsg(String(e));
    }
  };

  return (
    <div className="panel">
      <h2>Live vs backtest — how we catch the backtest lying</h2>
      {report ? (
        <>
          {report.summary.map((line, i) => (
            <p
              key={i}
              className={line.includes("MODEL TOO KIND") ? "" : "secondary"}
              style={
                line.includes("MODEL TOO KIND")
                  ? { color: "var(--status-serious)" }
                  : undefined
              }
            >
              {line}
            </p>
          ))}
          {Object.entries(report.data_errors).map(([sym, err]) => (
            <p key={sym} className="muted" style={{ fontSize: 12 }}>
              {sym}: market data unavailable for comparison — {err}
            </p>
          ))}
        </>
      ) : (
        <p className="muted">No live report loaded.</p>
      )}
      <h2 style={{ marginTop: "1rem" }}>Log a real trade (you executed it manually)</h2>
      <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
        <input
          value={form.symbol}
          onChange={(e) => setForm({ ...form, symbol: e.target.value })}
          placeholder="symbol"
          style={{ width: 110 }}
        />
        <select
          value={form.side}
          onChange={(e) => setForm({ ...form, side: e.target.value })}
        >
          <option value="buy">buy</option>
          <option value="sell">sell</option>
        </select>
        {(["size", "intended_price", "fill_price", "fees"] as const).map((k) => (
          <input
            key={k}
            value={form[k]}
            onChange={(e) => setForm({ ...form, [k]: e.target.value })}
            placeholder={k.replace("_", " ")}
            style={{ width: 120 }}
            inputMode="decimal"
          />
        ))}
        <button onClick={submit}>Log trade</button>
      </div>
      {msg && <p className="secondary">{msg}</p>}
      <p className="muted" style={{ fontSize: 12, marginBottom: 0 }}>
        This records history for comparison. Nothing here places orders.
      </p>
    </div>
  );
}
