"""Volatility-aware slippage model.

Slippage is modelled as ``slippage_atr_mult * ATR / price``, floored at
``slippage_floor`` — never a flat percentage, because next-bar *open* fills land
on volatile prints. Two properties are guaranteed and tested:

1. The fraction is always >= 0 (slippage never helps you), and
2. it uses only PAST volatility: the fraction applied to a fill at bar ``t`` is
   derived from ATR known at bar ``t-1``'s close. There is no look-ahead in the
   cost model either.
"""

from __future__ import annotations

import pandas as pd

from quantlab.config import CostConfig
from quantlab.indicators.atr import atr


def compute_slippage_fraction(
    df: pd.DataFrame,
    cost: CostConfig,
    *,
    atr_window: int = 14,
) -> pd.Series:
    """Per-bar slippage fraction aligned to the FILL bar.

    The value at bar ``t`` is the slippage to apply to a fill occurring at bar
    ``t``'s open, and it is computed from ATR/price at ``t-1`` (the last fully
    closed bar before the fill) so the cost model has no look-ahead.

    Returns a non-negative Series; bars before ATR is defined fall back to the
    floor.
    """
    if cost.allow_zero_cost and cost.slippage_floor == 0 and cost.slippage_atr_mult == 0:
        return pd.Series(0.0, index=df.index)

    atr_frac = (cost.slippage_atr_mult * atr(df, atr_window) / df["close"])
    # Use ATR known at t-1 for a fill at t (no look-ahead), floor it, fill gaps.
    frac = atr_frac.shift(1)
    frac = frac.clip(lower=cost.slippage_floor)
    frac = frac.fillna(cost.slippage_floor)
    # Slippage can never be negative (never help the trader).
    return frac.clip(lower=0.0)
