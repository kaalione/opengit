import type { ReactNode } from "react";

export const metadata = {
  title: "quantlab — backtesting & live advisory (analysis only)",
  description:
    "Personal quantitative backtesting & live advisory tool. Analysis and decision support only — it does not place orders.",
};

const DISCLAIMER =
  "Backtested results DO NOT predict future returns. This is NOT financial advice. " +
  "This tool performs analysis and decision support only — it does not place orders. " +
  "You trade manually and own every decision.";

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body
        style={{
          fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
          margin: 0,
          background: "#0b0e14",
          color: "#d7dce5",
        }}
      >
        <main style={{ maxWidth: 900, margin: "0 auto", padding: "2rem 1.25rem" }}>
          {children}
        </main>
        {/* Disclaimer kept visible on every page, never buried. */}
        <footer
          style={{
            position: "sticky",
            bottom: 0,
            background: "#161b26",
            color: "#9aa4b2",
            fontSize: 12,
            padding: "0.6rem 1rem",
            borderTop: "1px solid #2a3142",
          }}
        >
          ⚠ {DISCLAIMER}
        </footer>
      </body>
    </html>
  );
}
