"""Honest reporting: cost attribution front-and-centre, plus a skeptical verdict.

The verdict's whole job is to stop me fooling myself:

* too few trades  -> lead with the sample-size warning, never a green light;
* gross P&L <= 0  -> "no edge, sizing won't fix it";
* gross > 0 but net < 0 -> "edge exists but eaten by costs", with a *caveated*
  minimum-size hypothesis (bigger size means more slippage, which the current
  model only captures if size-dependent slippage is enabled).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from quantlab.config import DISCLAIMER, CostConfig
from quantlab.metrics.core import Metrics


class VerdictLevel(str, Enum):
    UNTRUSTWORTHY = "untrustworthy"   # too few trades to say anything
    OVERFIT = "overfit"               # edge does not survive OOS / deflation
    NO_EDGE = "no_edge"               # gross is negative
    COSTS_KILL_EDGE = "costs_kill"    # gross positive, net negative
    NET_POSITIVE = "net_positive"     # net positive AND significant AND survives OOS


@dataclass
class Verdict:
    level: VerdictLevel
    headline: str
    detail: str

    @property
    def is_green(self) -> bool:
        return self.level == VerdictLevel.NET_POSITIVE


def compute_verdict(
    metrics: Metrics,
    *,
    fee_pct_of_gross_target: float = 0.20,
    walk_forward=None,
    deflated=None,
) -> Verdict:
    """Interpret the results skeptically. Centralized so CLI == dashboard.

    Gating order (a green light must clear ALL of these):
      1. enough trades to be significant,
      2. edge survives out-of-sample (if walk-forward supplied),
      3. deflated Sharpe is convincing after trial-counting (if supplied),
      4. gross is positive and net is positive after costs.
    """
    # 1. Sample size dominates everything: a low-N strategy never shows green.
    if not metrics.is_significant:
        return Verdict(
            level=VerdictLevel.UNTRUSTWORTHY,
            headline=metrics.sample_size_warning or "Too few trades to trust.",
            detail=(
                "Gather more closed trades (or more history) before drawing any "
                "conclusion. No verdict on edge can be trusted at this N."
            ),
        )

    # 2. Out-of-sample collapse -> overfit, no matter how good in-sample looks.
    if walk_forward is not None and walk_forward.likely_overfit_by_oos:
        return Verdict(
            level=VerdictLevel.OVERFIT,
            headline="Likely overfit — edge does not survive out of sample.",
            detail=(
                f"In-sample per-period Sharpe {walk_forward.is_sharpe_pp:.3f} vs "
                f"out-of-sample {walk_forward.oos_sharpe_pp:.3f} "
                f"(OOS/IS ratio {walk_forward.divergence_ratio:.2f}, below the "
                f"{walk_forward.divergence_threshold:.0%} threshold). The tuned "
                "parameters captured in-sample noise, not a real edge."
            ),
        )

    # 3. Deflated Sharpe: after counting how many configs were tried, is the
    #    edge still convincing? DSR < 0.95 means we cannot rule out a lucky pick.
    if deflated is not None and deflated.likely_overfit_by_dsr:
        return Verdict(
            level=VerdictLevel.OVERFIT,
            headline="Likely overfit — deflated Sharpe is unconvincing after trial-counting.",
            detail=(
                f"Raw annualized Sharpe {deflated.raw_sharpe_annualized:.2f} across "
                f"{deflated.n_returns} bars, but after deflating for "
                f"{deflated.n_trials} evaluated configuration(s) the deflated Sharpe "
                f"(P[true SR > selection benchmark]) is only {deflated.deflated_sharpe:.2f} "
                "(want >= 0.95). The apparent edge may just be the best of many tries."
            ),
        )

    if metrics.gross_pnl <= 0:
        return Verdict(
            level=VerdictLevel.NO_EDGE,
            headline="No edge — the strategy is bad before costs; sizing won't fix it.",
            detail=(
                f"Gross P&L is {metrics.gross_pnl:,.2f} (before any fees/slippage). "
                "A strategy that loses money on clean prices cannot be rescued by "
                "trading bigger or paying lower fees."
            ),
        )

    if metrics.net_pnl < 0:
        # Edge exists gross, but costs eat it. Suggest a minimum size, caveated.
        suggestion = _min_size_hypothesis(metrics, fee_pct_of_gross_target)
        return Verdict(
            level=VerdictLevel.COSTS_KILL_EDGE,
            headline="Edge exists, but trades too small / fees too high — net is negative.",
            detail=suggestion,
        )

    survived = []
    if walk_forward is not None:
        survived.append("survived out-of-sample")
    if deflated is not None:
        survived.append(f"deflated Sharpe {deflated.deflated_sharpe:.2f}")
    extra = (" It also " + ", ".join(survived) + ".") if survived else (
        " Note: this run did NOT include a walk-forward/OOS or deflated-Sharpe "
        "check — run `quantlab walkforward` before trusting it."
    )
    return Verdict(
        level=VerdictLevel.NET_POSITIVE,
        headline="Net positive after realistic costs (at this sample size).",
        detail="Costs are accounted for and the strategy still nets a profit." + extra,
    )


def _min_size_hypothesis(metrics: Metrics, target: float) -> str:
    """A caveated 'trade bigger' HYPOTHESIS, never a conclusion."""
    return (
        f"Gross P&L is positive ({metrics.gross_pnl:,.2f}) but fees "
        f"({metrics.total_fees:,.2f}) + slippage ({metrics.total_slippage:,.2f}) "
        f"push net to {metrics.net_pnl:,.2f}. HYPOTHESIS (validate live, do not "
        f"treat as a conclusion): trading larger could drop fees below "
        f"{target:.0%} of gross — BUT bigger size means more market impact and "
        f"slippage, which the current model only captures if size-dependent "
        f"slippage is enabled. Test it with small real money before believing it."
    )


def _fmt(value: float, pct: bool = False, dp: int = 2) -> str:
    if value != value:  # NaN
        return "n/a (data missing)"
    if value in (float("inf"), float("-inf")):
        return "∞" if value > 0 else "-∞"
    return f"{value * 100:.{dp}f}%" if pct else f"{value:,.{dp}f}"


def format_report(result, metrics: Metrics, *, walk_forward=None, deflated=None, monte_carlo=None) -> str:
    """Render a full plain-text report. Cost attribution is the headline.

    Optionally folds in walk-forward/OOS, deflated-Sharpe, and Monte Carlo
    sections — and, crucially, passes those to the verdict so an OOS-failed or
    overfit strategy can never show a green light.
    """
    cost: CostConfig = result.cost
    fees_pct_gross = (
        metrics.total_fees / metrics.gross_pnl
        if metrics.gross_pnl > 0 else float("nan")
    )
    verdict = compute_verdict(metrics, walk_forward=walk_forward, deflated=deflated)

    lines = []
    lines.append("=" * 72)
    lines.append(f"  BACKTEST REPORT — {result.symbol} {result.timeframe} — {result.strategy_name}")
    lines.append("=" * 72)
    lines.append(f"  params           : {result.strategy_params}")
    lines.append(f"  fill basis       : {result.fill_price_basis}  (signal on close[T] -> fill open[T+1])")
    lines.append(f"  fees / side      : {cost.fee_per_side * 100:.3f}%")
    lines.append(f"  slippage model   : {cost.slippage_atr_mult}x ATR, floor {cost.slippage_floor * 100:.3f}%")
    lines.append(f"  risk-free rate   : {metrics.risk_free_rate_annual * 100:.2f}% annual (stated explicitly)")
    lines.append(f"  annualization    : {metrics.periods_per_year:g} periods/year")
    lines.append("")
    lines.append("  COST ATTRIBUTION (the number that actually hit the account)")
    lines.append("  " + "-" * 50)
    lines.append(f"    GROSS P&L      : {_fmt(metrics.gross_pnl)}")
    lines.append(f"    - Fees         : {_fmt(metrics.total_fees)}")
    lines.append(f"    - Slippage     : {_fmt(metrics.total_slippage)}")
    lines.append(f"    = NET P&L      : {_fmt(metrics.net_pnl)}")
    lines.append(f"    Fees % of gross: {_fmt(fees_pct_gross, pct=True)}")
    lines.append("")
    lines.append("  PERFORMANCE (NET, after costs)")
    lines.append("  " + "-" * 50)
    lines.append(f"    CAGR           : {_fmt(metrics.cagr, pct=True)}")
    lines.append(f"    Total return   : {_fmt(metrics.total_return, pct=True)}")
    lines.append(f"    Sharpe         : {_fmt(metrics.sharpe)}")
    lines.append(f"    Sortino        : {_fmt(metrics.sortino)}")
    lines.append(f"    Max drawdown   : {_fmt(metrics.max_drawdown, pct=True)}")
    lines.append(f"    Avg DD recovery: {_fmt(metrics.avg_drawdown_recovery_periods)} bars")
    lines.append(f"    Win rate       : {_fmt(metrics.win_rate, pct=True)}")
    lines.append(f"    Profit factor  : {_fmt(metrics.profit_factor)}")
    lines.append(f"    Exposure       : {_fmt(metrics.exposure, pct=True)}")
    lines.append(f"    Closed trades  : {metrics.n_trades}")
    if walk_forward is not None:
        lines.append("")
        lines.extend(_walk_forward_lines(walk_forward))
    if deflated is not None:
        lines.append("")
        lines.extend(_deflated_lines(deflated))
    if monte_carlo is not None:
        lines.append("")
        lines.extend(_monte_carlo_lines(monte_carlo))

    lines.append("")
    lines.append("  VERDICT")
    lines.append("  " + "-" * 50)
    lines.append(f"    [{verdict.level.value.upper()}] {verdict.headline}")
    for chunk in _wrap(verdict.detail, width=66):
        lines.append(f"    {chunk}")
    if metrics.sample_size_warning and verdict.level is not VerdictLevel.UNTRUSTWORTHY:
        lines.append(f"    NOTE: {metrics.sample_size_warning}")
    lines.append("")
    lines.append("  " + DISCLAIMER)
    lines.append("=" * 72)
    return "\n".join(lines)


def _walk_forward_lines(wf) -> list[str]:
    ln = ["  WALK-FORWARD / OUT-OF-SAMPLE (overfitting defense)", "  " + "-" * 50]
    headline = "IN-SAMPLE (OPTIMISTIC)" if wf.headline_is_optimistic else "OUT-OF-SAMPLE (headline)"
    ln.append(f"    OOS split at    : {wf.oos_start}  (headline = {headline})")
    ln.append(f"    best params     : {wf.best_params}   from {wf.n_configs_this_run} configs")
    ln.append(f"    IS  Sharpe (ann): {_fmt(wf.is_metrics.sharpe)}   OOS Sharpe (ann): {_fmt(wf.oos_metrics.sharpe)}")
    ratio = wf.divergence_ratio
    ln.append(f"    OOS/IS ratio    : {_fmt(ratio)} (threshold {wf.divergence_threshold:.0%})")
    if wf.likely_overfit_by_oos:
        ln.append("    FLAG            : LIKELY OVERFIT — edge does not survive out of sample.")
    else:
        ln.append("    OOS check       : edge holds up out of sample (necessary, not sufficient).")
    return ln


def _deflated_lines(d) -> list[str]:
    ln = ["  DEFLATED SHARPE (trial-counting correction)", "  " + "-" * 50]
    ln.append(f"    raw Sharpe (ann): {_fmt(d.raw_sharpe_annualized)}  over {d.n_returns} bars")
    ln.append(f"    trials counted  : {d.n_trials}   selection benchmark SR*: {_fmt(d.expected_max_sharpe)} (per-period)")
    ln.append(f"    PSR (SR>0)      : {_fmt(d.psr_vs_zero)}")
    ln.append(f"    DEFLATED Sharpe : {_fmt(d.deflated_sharpe)}   (P[edge real after {d.n_trials} trials]; want >= 0.95)")
    if d.likely_overfit_by_dsr:
        ln.append("    FLAG            : deflated Sharpe unconvincing — may be a lucky pick.")
    return ln


def _monte_carlo_lines(mc) -> list[str]:
    ln = ["  MONTE CARLO (robustness)", "  " + "-" * 50]
    block = f", mean block {mc.mean_block:g} bars" if mc.mean_block else ""
    ln.append(f"    method          : {mc.method}{block}")
    ln.append(f"    runs / seed     : {mc.n_runs:,} / {mc.seed}  (reproducible)")
    if mc.optimistic_warning:
        ln.append(f"    WARNING         : {mc.optimistic_warning}")
    ln.append(f"    prob of loss    : {_fmt(mc.prob_of_loss, pct=True)}")
    p = mc.return_percentiles
    ln.append("    return pctiles  : " + "  ".join(f"p{q}={_fmt(p[q], pct=True)}" for q in (5, 25, 50, 75, 95)))
    ln.append(f"    worst-case DD   : {_fmt(mc.worst_case_drawdown, pct=True)}   median DD: {_fmt(mc.median_drawdown, pct=True)}")
    return ln


def _wrap(text: str, width: int = 66):
    import textwrap
    return textwrap.wrap(text, width=width)
