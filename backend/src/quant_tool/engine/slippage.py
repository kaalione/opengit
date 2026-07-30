"""Volatility-aware slippage model.

Slippage ALWAYS hurts: the engine hands these per-bar fractions to vectorbt,
which raises buy fills and lowers sell fills by the fraction — it can never
work in the trader's favor. The fraction at bar T uses the ATR through bar
T-1 (the last value knowable at T's open) and never drops below the floor.
"""

from __future__ import annotations

import pandas as pd

from ..indicators import atr
from .costs import CostConfig


def slippage_fractions(ohlcv: pd.DataFrame, costs: CostConfig) -> pd.Series:
    """Per-bar adverse slippage fraction for fills at that bar's open.

    ``fraction[T] = max(slippage_atr_fraction * ATR[T-1] / open[T], floor)``.

    ATR is shifted by one bar because the ATR including bar T is only known at
    bar T's close — using it for a fill at T's open would itself be a small
    look-ahead. During the ATR warm-up window the floor applies.
    """
    if costs.unrealistic:
        return pd.Series(0.0, index=ohlcv.index)
    known_atr = atr(ohlcv, costs.atr_period).shift(1)
    frac = (costs.slippage_atr_fraction * known_atr / ohlcv["open"]).fillna(0.0)
    return frac.clip(lower=costs.slippage_floor)
