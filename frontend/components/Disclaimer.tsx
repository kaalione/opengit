/** Always-visible disclaimer banner. Required on every dashboard view. */
export function Disclaimer() {
  return (
    <div
      style={{
        background: "#3b2f16",
        color: "#f0c674",
        padding: "0.6rem 1rem",
        fontSize: "0.85rem",
        borderBottom: "1px solid #6b5a2a",
      }}
    >
      Backtested results do NOT predict future returns. This is not financial
      advice. This tool performs analysis only and never places orders.
    </div>
  );
}
