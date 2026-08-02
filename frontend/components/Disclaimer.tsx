/** Always-visible disclaimer banner. Required on every dashboard view. */
export function Disclaimer() {
  return (
    <div
      style={{
        background: "var(--surface-1)",
        color: "var(--status-warning)",
        padding: "0.55rem 1rem",
        fontSize: "0.85rem",
        borderBottom: "1px solid var(--border)",
      }}
    >
      <span aria-hidden>⚠ </span>
      <span style={{ color: "var(--text-secondary)" }}>
        Backtested results do NOT predict future returns. This is not
        financial advice. This tool performs analysis only and never places
        orders.
      </span>
    </div>
  );
}
