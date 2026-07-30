"""Plain-text report rendering.

The report is the single source of truth for what a run produced. The
frontend displays these same numbers; it never recomputes. Disclaimers and
assumptions (risk-free rate, execution rule, cost model, data provenance)
are printed on EVERY report, not buried.
"""

from __future__ import annotations

import math

from .. import config
from .backtest import BacktestResult
from .metrics import Metrics


def _fmt(value: float | None, kind: str = "num") -> str:
    if value is None:
        return "n/a (not computable)"
    if isinstance(value, float) and math.isinf(value):
        return "inf (no losing trades — suspicious at low N)"
    if kind == "pct":
        return f"{value:.2%}"
    return f"{value:.3f}"


def _metrics_block(m: Metrics) -> list[str]:
    lines = [
        f"  CAGR:                {_fmt(m.cagr, 'pct')}",
        f"  Sharpe:              {_fmt(m.sharpe)}",
        f"  Sortino:             {_fmt(m.sortino)}",
        f"  Max drawdown:        {_fmt(m.max_drawdown, 'pct')}",
    ]
    rec = (
        f"{m.avg_recovery_bars:.1f} bars"
        if m.avg_recovery_bars is not None
        else "n/a (no completed recoveries)"
    )
    if m.in_open_drawdown:
        rec += " — currently IN an unrecovered drawdown"
    lines += [
        f"  Avg DD recovery:     {rec}",
        f"  Win rate:            {_fmt(m.win_rate, 'pct')}",
        f"  Profit factor:       {_fmt(m.profit_factor)}",
        f"  Exposure:            {_fmt(m.exposure, 'pct')}",
        f"  Total return:        {_fmt(m.total_return, 'pct')}",
        f"  Closed trades:       {m.n_closed_trades}"
        + (f" (+{m.n_open_trades} still open)" if m.n_open_trades else ""),
    ]
    return lines


def render_report(result: BacktestResult) -> str:
    """Render a full honest report for one backtest run."""
    p = result.provenance
    net, gross = result.net, result.gross
    bar = "=" * 72
    thin = "-" * 72
    lines: list[str] = [
        bar,
        config.DISCLAIMER,
        bar,
        f"Strategy:   {result.strategy}",
        f"Data:       {p['provider']}  {p['symbol']}  {p['timeframe']}  "
        f"[{p['asset_class']}]  cache={p['cache']}",
        f"Range:      {p['start']} → {p['end']}  ({p['bars']} bars, "
        f"{p['periods_per_year']:.1f} periods/year)",
        f"Adjustment: {p['adjustment']}",
        f"Execution:  {result.execution_rule}",
        f"Costs:      {result.cost_model}",
        f"Risk-free:  {result.risk_free_rate:.2%} annual (assumption, stated "
        "explicitly — affects Sharpe/Sortino)",
        f"Init cash:  {result.init_cash:,.2f}",
        thin,
        "VERDICT",
    ]
    lines += [f"  {v}" for v in result.verdict]
    lines += [
        thin,
        "COST ATTRIBUTION (same trades, decomposed)",
        f"  Gross trade P&L:     {net.extras.get('sum_trade_gross', 0.0):,.2f}",
        f"  Fees paid:           -{net.total_fees:,.2f}",
        f"  Slippage cost:       -{net.total_slippage:,.2f}",
        f"  Net trade P&L:       {net.extras.get('sum_trade_net', 0.0):,.2f}",
        thin,
        "NET METRICS (after fees + slippage — the headline)",
        *_metrics_block(net),
        thin,
        "GROSS METRICS (zero-cost baseline — for attribution only, NOT real)",
        *_metrics_block(gross),
        bar,
        config.DISCLAIMER,
        bar,
    ]
    return "\n".join(lines)
