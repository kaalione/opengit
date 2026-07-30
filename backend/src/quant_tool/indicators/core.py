"""Causal (non-leaking) indicators.

CONTRACT: every indicator here may use data only up to and including bar T's
close to produce its value at T. No centered windows, no negative shifts, no
full-series normalization. Each one is verified by the truncation test in
``quant_tool.indicators.leakage`` (see tests/test_indicator_leakage.py) —
recomputing on data truncated at T must reproduce the exact value at T.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average over the trailing ``period`` bars (inclusive of T)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    return series.rolling(window=period, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder smoothing.

    Uses ``ewm(alpha=1/period, adjust=False)`` — a purely recursive filter,
    so the value at T depends only on data up to T.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 -> RS is inf -> RSI 100; both zero -> flat series -> 50.
    out = out.where(avg_loss != 0, 100.0)
    out = out.where((avg_gain != 0) | (avg_loss != 0), 50.0)
    out[avg_gain.isna() | avg_loss.isna()] = np.nan
    return out


def momentum(series: pd.Series, lookback: int) -> pd.Series:
    """Trailing rate of change: series[T] / series[T - lookback] - 1."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    return series / series.shift(lookback) - 1.0


def atr(ohlcv: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder). Causal: value at T uses bars <= T.

    Note for execution modelling: the ATR *including* bar T is only known at
    T's close. A fill at bar T+1's open may therefore use ``atr(...).shift(1)``
    evaluated at T+1 (i.e. the ATR through bar T) — never the ATR of the bar
    being filled.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    high, low, close = ohlcv["high"], ohlcv["low"], ohlcv["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
