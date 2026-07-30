"""RSI mean-reversion strategy."""

from __future__ import annotations

import pandas as pd

from ..indicators import rsi
from .base import Signals, Strategy


class RsiMeanReversionStrategy(Strategy):
    """Enter long when RSI drops below ``oversold``; exit above ``exit_level``.

    Uses Wilder RSI (causal). Level semantics, not cross semantics: while
    RSI stays below the entry level the entry signal stays True; the engine
    only opens a position when flat, so repeated Trues are harmless.
    """

    name = "rsi"

    def __init__(
        self, period: int = 14, oversold: float = 30.0, exit_level: float = 55.0
    ) -> None:
        if not 0 < oversold < exit_level < 100:
            raise ValueError("Require 0 < oversold < exit_level < 100")
        super().__init__(period=period, oversold=oversold, exit_level=exit_level)
        self.period = period
        self.oversold = oversold
        self.exit_level = exit_level

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        r = rsi(df["close"], self.period)
        entries = (r < self.oversold).fillna(False).astype(bool)
        exits = (r > self.exit_level).fillna(False).astype(bool)
        return Signals(entries=entries, exits=exits)
