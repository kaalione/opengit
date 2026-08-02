"""Live-vs-backtest comparison — how we catch the backtest lying.

For every real trade in the log, compare what actually happened (fill price,
fees) against what the cost model would have assumed at that moment:

- SLIPPAGE GAP: realized slippage fraction vs the model's ATR-based fraction
  for the bar containing the trade.
- FEE GAP: realized fee fraction vs the modelled per-side fee.
- PERFORMANCE GAP: the total money difference those gaps imply.

When realized slippage consistently exceeds the model, the report SUGGESTS
raising the model parameters to match observed reality (the backtest must
never look better than live trading).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..engine.costs import CostModel
from .trade_log import LiveTrade

#: Fraction of trades that must exceed the model before we call it
#: consistent underestimation (not just noise).
CONSISTENT_EXCEEDANCE = 0.7


@dataclass
class TradeComparison:
    trade: LiveTrade
    modeled_slippage: float | None  # None = no market data for that bar
    slippage_gap: float | None  # realized - modeled; positive = model too kind
    modeled_fee_fraction: float
    fee_gap: float
    cost_gap_amount: float | None  # in quote currency


@dataclass
class LiveComparison:
    per_trade: list[TradeComparison]
    n_trades: int
    n_with_model: int  # trades where a modeled bar was available
    n_excluded_no_data: int
    mean_realized_slippage: float | None
    mean_modeled_slippage: float | None
    mean_slippage_gap: float | None
    share_exceeding_model: float | None
    mean_fee_gap: float | None
    total_cost_gap_amount: float | None
    suggestion: str | None
    notes: list[str] = field(default_factory=list)

    def describe(self) -> list[str]:
        lines = [
            f"Live trades logged: {self.n_trades} "
            f"({self.n_with_model} comparable to the model, "
            f"{self.n_excluded_no_data} excluded — no market data for their bars).",
        ]
        if self.n_with_model == 0:
            lines.append(
                "No trades could be compared against the model. Nothing is "
                "estimated in place of missing data."
            )
            return lines + self.notes
        f = lambda v: "n/a" if v is None else f"{v:.4%}"  # noqa: E731
        lines += [
            f"Slippage — realized {f(self.mean_realized_slippage)} vs modeled "
            f"{f(self.mean_modeled_slippage)}; gap {f(self.mean_slippage_gap)} "
            f"({self.share_exceeding_model:.0%} of trades exceeded the model).",
            f"Fees — mean gap vs model: {f(self.mean_fee_gap)}.",
        ]
        if self.total_cost_gap_amount is not None:
            lines.append(
                f"Performance gap from costs: {self.total_cost_gap_amount:+,.2f} "
                "(positive = live costs worse than the backtest assumed)."
            )
        if self.suggestion:
            lines.append(self.suggestion)
        return lines + self.notes


def _bar_for(ts: pd.Timestamp, df: pd.DataFrame) -> int | None:
    """Index position of the bar containing ``ts``, or None."""
    if df is None or df.empty:
        return None
    pos = df.index.searchsorted(ts, side="right") - 1
    if pos < 0:
        return None
    return int(pos)


def compare_live_vs_model(
    trades: list[LiveTrade],
    market_data: dict[str, pd.DataFrame],
    costs: CostModel | None = None,
) -> LiveComparison:
    """Compare logged real trades against the cost model.

    Args:
        trades: real executed trades from the :class:`TradeLog`.
        market_data: symbol -> OHLCV frame covering the trade timestamps
            (from the data layer / cache). Symbols with no data lead to
            excluded-from-comparison trades, reported as such.
        costs: the cost model the backtests used (defaults to defaults).
    """
    costs = costs if costs is not None else CostModel()
    per_trade: list[TradeComparison] = []
    slip_fracs = {
        sym: costs.slippage_fractions(df) for sym, df in market_data.items()
    }

    for t in trades:
        df = market_data.get(t.symbol)
        pos = _bar_for(pd.Timestamp(t.timestamp), df) if df is not None else None
        modeled_slip: float | None = None
        if pos is not None:
            modeled_slip = float(slip_fracs[t.symbol].iloc[pos])
        realized_slip = t.realized_slippage_fraction
        fee_gap = t.realized_fee_fraction - costs.fees
        notional = t.size * t.intended_price
        per_trade.append(
            TradeComparison(
                trade=t,
                modeled_slippage=modeled_slip,
                slippage_gap=(
                    realized_slip - modeled_slip if modeled_slip is not None else None
                ),
                modeled_fee_fraction=costs.fees,
                fee_gap=fee_gap,
                cost_gap_amount=(
                    (realized_slip - modeled_slip + fee_gap) * notional
                    if modeled_slip is not None
                    else None
                ),
            )
        )

    with_model = [c for c in per_trade if c.modeled_slippage is not None]
    n_with = len(with_model)
    notes: list[str] = []
    if n_with == 0:
        return LiveComparison(
            per_trade=per_trade,
            n_trades=len(trades),
            n_with_model=0,
            n_excluded_no_data=len(trades),
            mean_realized_slippage=None,
            mean_modeled_slippage=None,
            mean_slippage_gap=None,
            share_exceeding_model=None,
            mean_fee_gap=None,
            total_cost_gap_amount=None,
            suggestion=None,
            notes=notes,
        )

    realized = np.array([c.trade.realized_slippage_fraction for c in with_model])
    modeled = np.array([c.modeled_slippage for c in with_model])
    gaps = realized - modeled
    fee_gaps = np.array([c.fee_gap for c in per_trade])
    share_exceed = float((gaps > 0).mean())

    suggestion: str | None = None
    if share_exceed >= CONSISTENT_EXCEEDANCE and gaps.mean() > 0:
        suggested_floor = float(np.median(realized))
        suggestion = (
            "⚠ MODEL TOO KIND: realized slippage exceeded the modeled "
            f"ATR-based slippage on {share_exceed:.0%} of trades. Suggest "
            f"raising the slippage floor toward the observed median "
            f"({suggested_floor:.4%}) and/or increasing slippage_atr_fraction "
            f"(current: floor {costs.slippage_floor:.4%}, "
            f"{costs.slippage_atr_fraction:.0%} of ATR) so the backtest "
            "stops flattering reality."
        )
    if n_with < 10:
        notes.append(
            f"Note: only {n_with} comparable trades — gap estimates are noisy; "
            "keep logging."
        )

    return LiveComparison(
        per_trade=per_trade,
        n_trades=len(trades),
        n_with_model=n_with,
        n_excluded_no_data=len(trades) - n_with,
        mean_realized_slippage=float(realized.mean()),
        mean_modeled_slippage=float(modeled.mean()),
        mean_slippage_gap=float(gaps.mean()),
        share_exceeding_model=share_exceed,
        mean_fee_gap=float(fee_gaps.mean()),
        total_cost_gap_amount=float(
            sum(c.cost_gap_amount for c in with_model if c.cost_gap_amount is not None)
        ),
        suggestion=suggestion,
        notes=notes,
    )
