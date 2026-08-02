"use client";

/**
 * Minimal SVG line chart. Displays backend-provided series verbatim — no
 * smoothing, no resampling, no client-side derivation of new numbers.
 * One y-axis only (never dual-axis). Crosshair + tooltip on hover.
 */

import { useMemo, useRef, useState } from "react";
import type { SeriesPoint } from "@/lib/api";

export interface ChartSeries {
  name: string;
  points: SeriesPoint[];
  colorVar: string; // CSS custom property, e.g. "--series-1"
}

interface Props {
  series: ChartSeries[];
  height?: number;
  valueFmt?: (v: number) => string;
  zeroLine?: boolean;
}

const M = { top: 12, right: 76, bottom: 22, left: 56 };

export function LineChart({
  series,
  height = 260,
  valueFmt = (v) => v.toFixed(2),
  zeroLine = false,
}: Props) {
  const width = 860;
  const ref = useRef<SVGSVGElement>(null);
  const [hover, setHover] = useState<number | null>(null);

  const model = useMemo(() => {
    const all = series.flatMap((s) =>
      s.points.filter((p): p is [string, number] => p[1] !== null),
    );
    if (all.length === 0) return null;
    const times = series[0].points.map((p) => new Date(p[0]).getTime());
    const values = all.map((p) => p[1]);
    const t0 = Math.min(...times);
    const t1 = Math.max(...times);
    let v0 = Math.min(...values, zeroLine ? 0 : Infinity);
    let v1 = Math.max(...values, zeroLine ? 0 : -Infinity);
    if (v0 === v1) {
      v0 -= 1;
      v1 += 1;
    }
    const x = (t: number) =>
      M.left + ((t - t0) / (t1 - t0 || 1)) * (width - M.left - M.right);
    const y = (v: number) =>
      M.top + (1 - (v - v0) / (v1 - v0)) * (height - M.top - M.bottom);
    return { times, t0, t1, v0, v1, x, y };
  }, [series, height, zeroLine]);

  if (!model) {
    return <p className="muted">No data to plot (backend sent none).</p>;
  }
  const { times, x, y, v0, v1 } = model;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => v0 + f * (v1 - v0));
  const xTickIdx = [0, 0.5, 1].map((f) =>
    Math.min(times.length - 1, Math.round(f * (times.length - 1))),
  );

  const onMove = (e: React.MouseEvent<SVGSVGElement>) => {
    const rect = ref.current?.getBoundingClientRect();
    if (!rect) return;
    const px = ((e.clientX - rect.left) / rect.width) * width;
    let best = 0;
    let bestD = Infinity;
    times.forEach((t, i) => {
      const d = Math.abs(x(t) - px);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    setHover(best);
  };

  return (
    <div style={{ position: "relative" }}>
      <svg
        ref={ref}
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", display: "block" }}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
        role="img"
        aria-label={`Line chart: ${series.map((s) => s.name).join(", ")}`}
      >
        {yTicks.map((v, i) => (
          <g key={i}>
            <line
              x1={M.left}
              x2={width - M.right}
              y1={y(v)}
              y2={y(v)}
              stroke="var(--grid)"
              strokeWidth={1}
            />
            <text
              x={M.left - 6}
              y={y(v) + 4}
              textAnchor="end"
              fontSize={11}
              fill="var(--text-muted)"
            >
              {valueFmt(v)}
            </text>
          </g>
        ))}
        {zeroLine && v0 < 0 && v1 > 0 && (
          <line
            x1={M.left}
            x2={width - M.right}
            y1={y(0)}
            y2={y(0)}
            stroke="var(--baseline)"
            strokeWidth={1}
          />
        )}
        {xTickIdx.map((i) => (
          <text
            key={i}
            x={x(times[i])}
            y={height - 6}
            textAnchor="middle"
            fontSize={11}
            fill="var(--text-muted)"
          >
            {new Date(times[i]).toISOString().slice(0, 10)}
          </text>
        ))}
        {series.map((s) => {
          const d = s.points
            .map((p, i) =>
              p[1] === null
                ? ""
                : `${i === 0 || s.points[i - 1][1] === null ? "M" : "L"}${x(
                    new Date(p[0]).getTime(),
                  ).toFixed(1)},${y(p[1]).toFixed(1)}`,
            )
            .join("");
          return (
            <path
              key={s.name}
              d={d}
              fill="none"
              stroke={`var(${s.colorVar})`}
              strokeWidth={2}
              strokeLinejoin="round"
            />
          );
        })}
        {/* direct labels at line ends */}
        {series.map((s) => {
          const last = [...s.points].reverse().find((p) => p[1] !== null);
          if (!last) return null;
          return (
            <text
              key={s.name}
              x={width - M.right + 6}
              y={y(last[1] as number) + 4}
              fontSize={11}
              fill="var(--text-secondary)"
            >
              {s.name}
            </text>
          );
        })}
        {hover !== null && (
          <line
            x1={x(times[hover])}
            x2={x(times[hover])}
            y1={M.top}
            y2={height - M.bottom}
            stroke="var(--baseline)"
            strokeWidth={1}
            strokeDasharray="3,3"
          />
        )}
      </svg>
      {hover !== null && (
        <div
          style={{
            position: "absolute",
            top: 4,
            left: 8,
            background: "var(--surface-1)",
            border: "1px solid var(--border)",
            borderRadius: 6,
            padding: "0.3rem 0.6rem",
            fontSize: 12,
            pointerEvents: "none",
          }}
        >
          <div className="muted">
            {new Date(times[hover]).toISOString().slice(0, 10)}
          </div>
          {series.map((s) => {
            const v = s.points[hover]?.[1];
            return (
              <div key={s.name}>
                <span
                  style={{
                    display: "inline-block",
                    width: 8,
                    height: 8,
                    borderRadius: 2,
                    background: `var(${s.colorVar})`,
                    marginRight: 6,
                  }}
                />
                {s.name}:{" "}
                <span style={{ fontVariantNumeric: "tabular-nums" }}>
                  {v === null || v === undefined ? "n/a" : valueFmt(v)}
                </span>
              </div>
            );
          })}
        </div>
      )}
      {series.length >= 2 && (
        <div style={{ display: "flex", gap: "1rem", marginTop: 4 }}>
          {series.map((s) => (
            <span key={s.name} className="secondary" style={{ fontSize: 12 }}>
              <span
                style={{
                  display: "inline-block",
                  width: 10,
                  height: 10,
                  borderRadius: 2,
                  background: `var(${s.colorVar})`,
                  marginRight: 6,
                }}
              />
              {s.name}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
