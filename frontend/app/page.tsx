import { Disclaimer } from "@/components/Disclaimer";

export default function Home() {
  return (
    <main>
      <Disclaimer />
      <div style={{ padding: "2rem", maxWidth: "48rem" }}>
        <h1 style={{ fontSize: "1.4rem" }}>quantskeptic</h1>
        <p style={{ color: "#8f9aab", lineHeight: 1.6 }}>
          Dashboard scaffold (phase 1). The cost-attribution dashboard, live
          panels, and WebSocket push arrive in a later phase, after backend
          review.
        </p>
        <ul style={{ color: "#8f9aab", lineHeight: 1.8 }}>
          <li>
            This frontend <strong>displays</strong> backend-computed numbers.
            It never recomputes a metric.
          </li>
          <li>
            It never places orders. There is no execution code in this
            repository.
          </li>
        </ul>
      </div>
    </main>
  );
}
