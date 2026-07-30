"""Plain-text report rendering.

Every report states its assumptions (risk-free rate, cost model, annualization
factor, data provenance) and carries the disclaimer. The dashboard will render
the same numbers — the backend is the single source of truth and the frontend
never recomputes anything.
"""

from __future__ import annotations

import pandas as pd

from .engine.backtest import BacktestResult
from .metrics import MetricsReport

DISCLAIMER = (
    "DISCLAIMER: Backtested results do NOT predict future returns. This tool is\n"
    "for analysis and decision support only — it is not financial advice, and it\n"
    "never places orders."
)


def _fmt_pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.2%}"


def _fmt_num(x: float) -> str:
    if pd.isna(x):
        return "n/a"
    if x == float("inf"):
        return "inf"
    return f"{x:.2f}"


def render_report(
    result: BacktestResult,
    metrics: MetricsReport,
    provenance: dict[str, object],
    strategy_desc: str,
) -> str:
    """Render a full backtest report as text."""
    eq = result.equity_curve
    lines: list[str] = []
    add = lines.append

    add("=" * 74)
    add("BACKTEST REPORT")
    add("=" * 74)
    add(f"Strategy        : {strategy_desc}")
    for k in ("provider", "symbol", "timeframe", "adjustment", "cache"):
        if k in provenance:
            add(f"{k.capitalize():16}: {provenance[k]}")
    add(f"Period          : {eq.index[0]} .. {eq.index[-1]}  ({len(eq)} bars)")
    add(f"Initial cash    : {result.init_cash:,.2f}")
    add("-" * 74)
    add("ASSUMPTIONS (stated, not implied)")
    add(f"  Cost model          : {result.costs.label}")
    add(f"  Execution           : signal on bar close -> fill at NEXT bar open (enforced)")
    add(f"  Risk-free rate      : {metrics.risk_free_rate:.2%} annual (used for Sharpe/Sortino)")
    add(f"  Annualization       : {metrics.periods_per_year:g} periods/year (from provider/timeframe)")
    if result.costs.unrealistic:
        add("  *** UNREALISTIC MODE: costs disabled by explicit flag. OPTIMISTIC. ***")
    add("-" * 74)
    add("SAMPLE SIZE")
    add(f"  {metrics.sample_verdict}")
    add("-" * 74)
    add("COST ATTRIBUTION (all trades)")
    add(f"  GROSS P&L           : {metrics.gross_pnl:,.2f}")
    add(f"  Fees paid           : {metrics.total_fees:,.2f}")
    add(f"  Slippage cost       : {metrics.total_slippage:,.2f}")
    add(f"  NET P&L             : {metrics.net_pnl:,.2f}")
    if metrics.gross_pnl > 0:
        cost_share = (metrics.total_fees + metrics.total_slippage) / metrics.gross_pnl
        add(f"  Costs as % of gross : {cost_share:.1%}")
    add("-" * 74)
    add("METRICS (net of all costs)")
    add(f"  Final equity        : {float(eq.iloc[-1]):,.2f}")
    add(f"  CAGR                : {_fmt_pct(metrics.cagr)}")
    add(f"  Sharpe              : {_fmt_num(metrics.sharpe)}")
    add(f"  Sortino             : {_fmt_num(metrics.sortino)}")
    add(f"  Max drawdown        : {_fmt_pct(metrics.max_drawdown)}")
    add(f"  Avg DD recovery     : {_fmt_num(metrics.avg_drawdown_recovery_days)} days")
    add(f"  Win rate            : {_fmt_pct(metrics.win_rate)}")
    add(f"  Profit factor       : {_fmt_num(metrics.profit_factor)}")
    add(f"  Exposure            : {_fmt_pct(metrics.exposure)}")
    add(f"  Closed trades       : {metrics.trade_count}"
        + (f"  (+{metrics.open_trade_count} still open)" if metrics.open_trade_count else ""))
    add("=" * 74)
    add(DISCLAIMER)
    add("=" * 74)
    return "\n".join(lines)
