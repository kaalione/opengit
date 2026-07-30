import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "quant-tool dashboard",
  description:
    "Backtesting & live trading analysis. Analysis only — never places orders.",
};

const DISCLAIMER =
  "Backtested results do not predict future returns. This is not financial " +
  "advice. This tool never places orders — all trading is manual.";

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body
        style={{
          fontFamily: "ui-sans-serif, system-ui, sans-serif",
          margin: 0,
          background: "#0b0e14",
          color: "#e6e6e6",
          minHeight: "100vh",
          display: "flex",
          flexDirection: "column",
        }}
      >
        <main style={{ flex: 1, maxWidth: 960, margin: "0 auto", padding: "2rem 1rem" }}>
          {children}
        </main>
        {/* Disclaimer is part of the layout so no page can ship without it. */}
        <footer
          style={{
            borderTop: "1px solid #2a2f3a",
            padding: "0.75rem 1rem",
            fontSize: "0.8rem",
            color: "#9aa4b2",
            textAlign: "center",
          }}
        >
          {DISCLAIMER}
        </footer>
      </body>
    </html>
  );
}
