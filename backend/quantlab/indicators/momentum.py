"""Momentum / rate-of-change indicator.

ROC at bar T uses close[T] and close[T-lookback] only — strictly backward-looking,
so it passes the leakage test.
"""

from __future__ import annotations

import pandas as pd


def _as_close(data: pd.DataFrame | pd.Series) -> pd.Series:
    return data if isinstance(data, pd.Series) else data["close"]


def roc(data: pd.DataFrame | pd.Series, lookback: int = 90) -> pd.Series:
    """Rate of change over ``lookback`` bars: close[T]/close[T-lookback] - 1."""
    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    close = _as_close(data)
    return close / close.shift(lookback) - 1.0
