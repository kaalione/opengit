export default function Home() {
  return (
    <section>
      <h1>quant-tool</h1>
      <p>
        Personal quantitative backtesting &amp; live trading-analysis dashboard.
        <strong> Analysis and decision support only — this tool never places orders.</strong>
      </p>
      <h2>Status: phase 1 (backend core) complete</h2>
      <p>
        The dashboard is intentionally a placeholder until the phase-1 review.
        Design rule already in force: <em>this frontend never recomputes
        metrics</em> — it will only display numbers produced by the Python
        backend (REST + WebSocket push), so the dashboard and CLI can never
        diverge.
      </p>
      <p>Planned panels (post-review): cost attribution (gross / fees / slippage /
        net), verdicts with overfitting &amp; sample-size flags, gross-vs-net equity
        curves, drawdowns, live-vs-backtest gap, trade log, and the live advisory
        panel.
      </p>
    </section>
  );
}
