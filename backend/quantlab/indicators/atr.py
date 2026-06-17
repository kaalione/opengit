"""Average True Range — drives the volatility-aware slippage model.

Slippage is modelled as a multiple of ATR (as a fraction of price) because
next-bar *open* fills land on volatile prints; a flat percentage understates
that. ATR here is a trailing rolling mean of True Range, so it is leakage-free.
"""

from __future__ import annotations

import pandas as pd


def true_range(df: pd.DataFrame) -> pd.Series:
    """True Range = max(H-L, |H-prevC|, |L-prevC|)."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    ranges = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Trailing Average True Range over ``window`` bars.

    Uses ``min_periods=window`` so early bars (where a full window has not yet
    accumulated) are NaN rather than a peek-influenced partial.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    tr = true_range(df)
    return tr.rolling(window=window, min_periods=window).mean()
