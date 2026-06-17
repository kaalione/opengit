export default function Home() {
  return (
    <div>
      <h1 style={{ fontSize: 22 }}>quantlab</h1>
      <p style={{ color: "#9aa4b2" }}>
        Personal quantitative backtesting &amp; live advisory tool.
      </p>

      <section
        style={{
          border: "1px solid #2a3142",
          borderRadius: 8,
          padding: "1rem 1.25rem",
          marginTop: "1.5rem",
        }}
      >
        <h2 style={{ fontSize: 16, marginTop: 0 }}>Scaffold only — dashboard is next</h2>
        <p>
          This frontend is intentionally a thin scaffold for now. The interactive
          dashboard (cost attribution, equity curve, verdict panel, live-vs-backtest,
          live advisory) is the next milestone, after backend review.
        </p>
        <p>
          <strong>Boundary:</strong> this tool is for analysis and decision support
          only. It does <strong>not</strong> place orders. You trade manually.
        </p>
        <p style={{ color: "#9aa4b2", fontSize: 13 }}>
          The frontend never recomputes metrics — it only displays numbers the
          Python backend produced, so the dashboard and the CLI can never diverge.
        </p>
      </section>
    </div>
  );
}
