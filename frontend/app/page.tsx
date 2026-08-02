"use client";

import { useCallback, useEffect, useState } from "react";
import {
  get,
  post,
  type LiveReportPayload,
  type WalkForwardPayload,
} from "@/lib/api";
import { useLive } from "@/lib/useLive";
import { AdvisoryPanel } from "@/components/AdvisoryPanel";
import { ComparisonTable } from "@/components/ComparisonTable";
import { CostAttribution } from "@/components/CostAttribution";
import { Disclaimer } from "@/components/Disclaimer";
import { LineChart } from "@/components/LineChart";
import { LiveVsBacktest } from "@/components/LiveVsBacktest";
import { MetricsGrid } from "@/components/MetricsGrid";
import { TradeTable } from "@/components/TradeTable";
import { VerdictPanel } from "@/components/VerdictPanel";

export default function Home() {
  const { payload: advisory, connection } = useLive();
  const [form, setForm] = useState({
    symbol: "BTC/USDT",
    timeframe: "1d",
    years: "5",
    strategy: "sma",
  });
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [wf, setWf] = useState<WalkForwardPayload | null>(null);
  const [runs, setRuns] = useState<WalkForwardPayload[]>([]);
  const [liveReport, setLiveReport] = useState<LiveReportPayload | null>(null);

  const loadLiveReport = useCallback(() => {
    get<LiveReportPayload>("/api/live/report")
      .then(setLiveReport)
      .catch(() => setLiveReport(null));
  }, []);
  useEffect(loadLiveReport, [loadLiveReport]);

  const run = async () => {
    setRunning(true);
    setError(null);
    try {
      const result = await post<WalkForwardPayload>("/api/walkforward", {
        symbol: form.symbol,
        timeframe: form.timeframe,
        years: parseFloat(form.years),
        strategy: form.strategy,
      });
      setWf(result);
      setRuns((r) => [...r, result]);
    } catch (e) {
      setError(String(e)); // the backend's honest refusal, verbatim
    } finally {
      setRunning(false);
    }
  };

  return (
    <main>
      <Disclaimer />
      <div style={{ padding: "1.25rem", maxWidth: 960, margin: "0 auto" }}>
        <h1 style={{ fontSize: "1.3rem", marginTop: 0 }}>
          quantskeptic{" "}
          <span className="muted" style={{ fontWeight: 400, fontSize: "0.9rem" }}>
            — analysis & decision support. Never places orders.
          </span>
        </h1>

        <AdvisoryPanel
          items={advisory?.items ?? []}
          updatedAt={advisory?.updated_at ?? null}
          connection={connection}
        />

        <div className="panel">
          <h2>Run walk-forward evaluation (the honest default)</h2>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <input
              value={form.symbol}
              onChange={(e) => setForm({ ...form, symbol: e.target.value })}
              style={{ width: 120 }}
            />
            <select
              value={form.timeframe}
              onChange={(e) => setForm({ ...form, timeframe: e.target.value })}
            >
              {["1d", "4h", "1h"].map((tf) => (
                <option key={tf}>{tf}</option>
              ))}
            </select>
            <input
              value={form.years}
              onChange={(e) => setForm({ ...form, years: e.target.value })}
              style={{ width: 60 }}
              inputMode="decimal"
            />
            <select
              value={form.strategy}
              onChange={(e) => setForm({ ...form, strategy: e.target.value })}
            >
              {["sma", "rsi", "momentum"].map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
            <button onClick={run} disabled={running}>
              {running ? "Running…" : "Run walk-forward"}
            </button>
          </div>
          <p className="muted" style={{ fontSize: 12, marginBottom: 0 }}>
            Params are selected on the in-sample segment; every number shown
            below comes from the out-of-sample segment. In-sample-only reports
            exist only behind an explicit flag (CLI) and are labelled
            OPTIMISTIC.
          </p>
          {error && (
            <p style={{ color: "var(--status-critical)" }}>{error}</p>
          )}
        </div>

        {wf && (
          <>
            <VerdictPanel wf={wf} />
            <CostAttribution net={wf.oos.net} />
            <div className="panel">
              <h2>Equity — gross vs net (OOS), cost drag made visual</h2>
              <LineChart
                series={[
                  { name: "Net", points: wf.oos.equity_net, colorVar: "--series-1" },
                  {
                    name: "Gross",
                    points: wf.oos.equity_gross,
                    colorVar: "--series-2",
                  },
                ]}
              />
            </div>
            <div className="panel">
              <h2>Drawdown (net, OOS)</h2>
              <LineChart
                series={[
                  {
                    name: "Net drawdown",
                    points: wf.oos.drawdown_net,
                    colorVar: "--series-1",
                  },
                ]}
                height={160}
                valueFmt={(v) => `${(v * 100).toFixed(1)}%`}
                zeroLine
              />
            </div>
            <MetricsGrid net={wf.oos.net} gross={wf.oos.gross} />
            <TradeTable trades={wf.oos.trades} />
          </>
        )}

        <ComparisonTable runs={runs} />
        <LiveVsBacktest report={liveReport} onLogged={loadLiveReport} />

        <p className="muted" style={{ fontSize: 12 }}>
          {advisory?.disclaimer ??
            "Backtested results do not predict future returns. This is not financial advice."}
        </p>
      </div>
    </main>
  );
}
