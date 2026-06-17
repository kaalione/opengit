"""Shared synthetic fixtures.

All tests run on synthetic data generated here — clearly labelled as synthetic.
We never pass synthetic data off as real market data; it exists only to prove the
engine's *logic* (timing, leakage, cost direction, annualization) is correct.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.strategies.base import Signals, Strategy


def make_ohlcv(n: int = 400, seed: int = 0, freq: str = "1D", start: str = "2019-01-01") -> pd.DataFrame:
    """Deterministic synthetic OHLCV with open != close and a real H/L envelope."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    rets = rng.normal(0.0004, 0.02, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.empty(n)
    open_[0] = 100.0
    # Open gaps away from the prior close, so open and close genuinely differ.
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.006, n - 1))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.01, n)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.01, n)))
    volume = rng.uniform(100.0, 1000.0, n)
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )
    df.index.name = "timestamp"
    return df


class FixedSignalStrategy(Strategy):
    """A strategy that emits exactly the boolean signals it is handed.

    Used to place an entry on a KNOWN bar so the execution-timing test can assert
    the fill lands on the NEXT bar's open.
    """

    name = "fixed"

    def __init__(self, entries: np.ndarray, exits: np.ndarray):
        self._entries = entries
        self._exits = exits

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        return Signals(
            entries=pd.Series(self._entries, index=df.index),
            exits=pd.Series(self._exits, index=df.index),
        )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()
