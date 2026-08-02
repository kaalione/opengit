/** Status chip: reserved status colors, always icon + label, never color alone. */
export type StatusKind = "good" | "warning" | "serious" | "critical";

const ICONS: Record<StatusKind, string> = {
  good: "✓",
  warning: "⚠",
  serious: "⚠",
  critical: "✕",
};

export function StatusFlag({
  kind,
  children,
}: {
  kind: StatusKind;
  children: React.ReactNode;
}) {
  return (
    <span className="statusflag" style={{ color: `var(--status-${kind})` }}>
      <span aria-hidden>{ICONS[kind]}</span>
      <span style={{ color: "var(--text-primary)" }}>{children}</span>
    </span>
  );
}
