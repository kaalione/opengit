"""Shared fixtures: seeded synthetic OHLCV with valid bar geometry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_ohlcv(n: int = 400, seed: int = 7, start_price: float = 100.0) -> pd.DataFrame:
    """Seeded random-walk OHLCV with guaranteed low <= open/close <= high."""
    rng = np.random.default_rng(seed)
    log_ret = rng.normal(0.0003, 0.02, size=n)
    close = start_price * np.exp(np.cumsum(log_ret))
    open_ = np.empty(n)
    open_[0] = start_price
    # next open gaps away from prior close — makes same-bar-close cheating detectable
    open_[1:] = close[:-1] * np.exp(rng.normal(0.0, 0.005, size=n - 1))
    hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.004, size=n)))
    lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.004, size=n)))
    vol = rng.uniform(100, 1000, size=n)
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    df = pd.DataFrame(
        {"open": open_, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx
    )
    df.attrs["periods_per_year"] = 365.0
    return df


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()
