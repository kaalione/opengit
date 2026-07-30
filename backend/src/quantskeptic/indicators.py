"""Causal technical indicators.

CONTRACT: every function here is CAUSAL — the value at bar T uses data up to
and including bar T's close, never anything later. Each indicator must pass
:func:`quantskeptic.leakage.check_causality`; the test suite enforces this,
and any new indicator added here must be added to that test's parametrize
list.

Rolling/EWM operations in pandas are backward-looking by construction. What
is FORBIDDEN here: ``center=True`` windows, ``.shift(-n)``, and any
whole-series statistic (e.g. z-scoring by the full-sample mean/std).
"""

from __future__ import annotations

import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple moving average of the last ``period`` values (causal).

    First ``period - 1`` bars are NaN (warm-up) — reported as NaN, not
    guessed.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    return series.rolling(window=period, min_periods=period).mean()


def roc(series: pd.Series, period: int) -> pd.Series:
    """Rate of change (momentum): fractional change vs ``period`` bars ago."""
    if period < 1:
        raise ValueError("period must be >= 1")
    return series.pct_change(periods=period)


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI (causal, recursive smoothing).

    Uses ``ewm(alpha=1/period, adjust=False)`` which is the standard
    recursive Wilder smoothing: the value at T depends only on bars <= T.
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 -> RS is inf -> RSI 100; make that explicit, not NaN.
    out = out.where(avg_loss != 0.0, 100.0)
    # But keep warm-up NaN as NaN.
    out[avg_gain.isna() | avg_loss.isna()] = float("nan")
    return out


def true_range(df: pd.DataFrame) -> pd.Series:
    """True range per bar: max(H-L, |H-prev C|, |L-prev C|). Causal."""
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average true range, Wilder smoothing (causal)."""
    if period < 1:
        raise ValueError("period must be >= 1")
    tr = true_range(df)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
