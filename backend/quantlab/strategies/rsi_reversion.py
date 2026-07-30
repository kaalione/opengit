"""RSI mean-reversion: buy oversold, exit on reversion to the mean.

Entry when RSI crosses DOWN through ``oversold``; exit when RSI crosses UP
through ``exit_level``. Both use only bars T and T-1, so no look-ahead.
"""

from __future__ import annotations

import pandas as pd

from quantlab.indicators.rsi import rsi
from quantlab.strategies.base import Signals, Strategy


class RsiMeanReversion(Strategy):
    name = "rsi_reversion"

    def __init__(self, window: int = 14, oversold: float = 30.0, exit_level: float = 50.0):
        if not (0 < oversold < exit_level < 100):
            raise ValueError("require 0 < oversold < exit_level < 100")
        self.window = window
        self.oversold = oversold
        self.exit_level = exit_level

    def params(self) -> dict:
        return {"window": self.window, "oversold": self.oversold, "exit_level": self.exit_level}

    def indicators(self):
        return (("rsi", lambda d: rsi(d, self.window)),)

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        r = rsi(df, self.window)
        below = r < self.oversold
        above_exit = r > self.exit_level

        entries = below & ~below.shift(1, fill_value=False)
        exits = above_exit & ~above_exit.shift(1, fill_value=False)

        valid = r.notna()
        entries = (entries & valid).fillna(False)
        exits = (exits & valid).fillna(False)
        return Signals(entries=entries, exits=exits)
