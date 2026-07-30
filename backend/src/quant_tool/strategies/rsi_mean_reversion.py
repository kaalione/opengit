"""RSI mean-reversion: buy oversold, exit once RSI normalizes."""

from __future__ import annotations

import pandas as pd

from ..indicators import rsi
from .base import Strategy


class RsiMeanReversion(Strategy):
    """Long while RSI recovers from oversold.

    Entry condition: RSI below ``oversold`` at the bar close.
    Exit condition: RSI above ``exit_level`` at the bar close.
    """

    name = "rsi_mean_reversion"

    def __init__(self, period: int = 14, oversold: float = 30.0, exit_level: float = 50.0) -> None:
        if not 0 < oversold < exit_level < 100:
            raise ValueError("Require 0 < oversold < exit_level < 100")
        self.period = period
        self.oversold = oversold
        self.exit_level = exit_level

    @property
    def params(self) -> dict[str, float | int]:
        return {"period": self.period, "oversold": self.oversold, "exit_level": self.exit_level}

    def indicators(self, ohlcv: pd.DataFrame) -> dict[str, pd.Series]:
        return {f"rsi_{self.period}": rsi(ohlcv["close"], self.period)}

    def generate_signals(self, ohlcv: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        r = self.indicators(ohlcv)[f"rsi_{self.period}"]
        entries = (r < self.oversold).fillna(False)
        exits = (r > self.exit_level).fillna(False)
        return entries.astype(bool), exits.astype(bool)
