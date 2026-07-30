"""Shared fixtures: synthetic OHLCV data.

Synthetic data here is used to test LOGIC (timing, leakage, cost math) —
tests never masquerade as market results. Real-market runs go through the
data layer and are labelled with their provenance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(
    n: int = 400,
    seed: int = 7,
    start: str = "2020-01-01",
    freq: str = "D",
    asset_class: str = "crypto",
    timeframe: str = "1d",
    drift: float = 0.0004,
    vol: float = 0.02,
) -> pd.DataFrame:
    """Random-walk OHLCV with valid OHLC relations and provenance attrs."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    log_ret = rng.normal(drift, vol, size=n)
    close = 100.0 * np.exp(np.cumsum(log_ret))
    open_ = np.empty(n)
    open_[0] = 100.0
    # Next open gaps slightly from prior close.
    open_[1:] = close[:-1] * np.exp(rng.normal(0, vol / 4, size=n - 1))
    span = np.abs(rng.normal(0, vol / 2, size=n)) * close
    high = np.maximum(open_, close) + span
    low = np.minimum(open_, close) - span * rng.uniform(0.3, 1.0, size=n)
    low = np.maximum(low, 1e-6)
    volume = rng.uniform(100, 1000, size=n)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    df.index.name = "timestamp"
    df.attrs.update(
        {
            "provider": "synthetic",
            "symbol": "TEST/SYN",
            "timeframe": timeframe,
            "asset_class": asset_class,
            "adjustment": "none-required (synthetic)",
            "periods_per_year": 365.0 if asset_class == "crypto" else 252.0,
            "cache": "n/a",
        }
    )
    return df


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()
