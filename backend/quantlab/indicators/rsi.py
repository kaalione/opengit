"""Relative Strength Index (Wilder).

Uses ``ewm(adjust=False)`` recursive smoothing, which depends only on past bars,
so the value at bar T is unchanged when future bars are removed — it passes the
leakage test. ``min_periods=window`` keeps early, under-determined bars NaN.
"""

from __future__ import annotations

import pandas as pd


def _as_close(data: pd.DataFrame | pd.Series) -> pd.Series:
    return data if isinstance(data, pd.Series) else data["close"]


def rsi(data: pd.DataFrame | pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI over ``window`` bars, in [0, 100]."""
    if window < 1:
        raise ValueError("window must be >= 1")
    close = _as_close(data)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - 100.0 / (1.0 + rs)
    # If avg_loss is 0 (only gains), RSI is 100 by definition.
    out = out.where(avg_loss != 0, 100.0)
    # Preserve the warm-up NaNs (before a full window exists).
    out[avg_gain.isna() | avg_loss.isna()] = float("nan")
    return out
