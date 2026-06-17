"""Report formatting. The backend produces every number and verdict here so the
CLI and the dashboard can never diverge."""

from quantlab.reporting.report import Verdict, compute_verdict, format_report

__all__ = ["Verdict", "compute_verdict", "format_report"]
