"""Simple moving average — the indicator behind the SMA-crossover strategy.

A trailing SMA uses only bars up to and including T, so it is leakage-free by
construction. ``assert_no_leakage`` proves it in the test-suite.
"""

from __future__ import annotations

import pandas as pd


def _as_close(data: pd.DataFrame | pd.Series) -> pd.Series:
    if isinstance(data, pd.Series):
        return data
    return data["close"]


def sma(data: pd.DataFrame | pd.Series, window: int) -> pd.Series:
    """Trailing simple moving average of close over ``window`` bars.

    ``min_periods=window`` means the value is NaN until a full window exists —
    we never average a partial, future-unknown window.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    close = _as_close(data)
    return close.rolling(window=window, min_periods=window).mean()
