import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = {
  title: "quantskeptic",
  description:
    "Honest backtesting & trading analysis. Analysis only — never places orders.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body
        style={{
          fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
          margin: 0,
          background: "#0b0e14",
          color: "#d8dee9",
        }}
      >
        {children}
      </body>
    </html>
  );
}
