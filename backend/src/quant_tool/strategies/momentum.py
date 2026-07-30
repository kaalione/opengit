"""Time-series momentum: long when trailing return is positive."""

from __future__ import annotations

import pandas as pd

from ..indicators import momentum
from .base import Strategy


class TimeSeriesMomentum(Strategy):
    """Long while the trailing ``lookback``-bar return is above ``threshold``."""

    name = "momentum"

    def __init__(self, lookback: int = 90, threshold: float = 0.0) -> None:
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        self.lookback = lookback
        self.threshold = threshold

    @property
    def params(self) -> dict[str, float | int]:
        return {"lookback": self.lookback, "threshold": self.threshold}

    def indicators(self, ohlcv: pd.DataFrame) -> dict[str, pd.Series]:
        return {f"momentum_{self.lookback}": momentum(ohlcv["close"], self.lookback)}

    def generate_signals(self, ohlcv: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        m = self.indicators(ohlcv)[f"momentum_{self.lookback}"]
        entries = (m > self.threshold).fillna(False)
        exits = (m < self.threshold).fillna(False)
        return entries.astype(bool), exits.astype(bool)
