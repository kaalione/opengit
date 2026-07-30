"""Momentum: long while trailing return over ``lookback`` exceeds a threshold.

Entry when ROC crosses ABOVE ``threshold``; exit when it crosses back below.
ROC is strictly backward-looking, so no look-ahead.
"""

from __future__ import annotations

import pandas as pd

from quantlab.indicators.momentum import roc
from quantlab.strategies.base import Signals, Strategy


class Momentum(Strategy):
    name = "momentum"

    def __init__(self, lookback: int = 90, threshold: float = 0.0):
        if lookback < 1:
            raise ValueError("lookback must be >= 1")
        self.lookback = lookback
        self.threshold = threshold

    def params(self) -> dict:
        return {"lookback": self.lookback, "threshold": self.threshold}

    def indicators(self):
        return (("roc", lambda d: roc(d, self.lookback)),)

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        m = roc(df, self.lookback)
        above = m > self.threshold

        entries = above & ~above.shift(1, fill_value=False)
        exits = ~above & above.shift(1, fill_value=False)

        valid = m.notna()
        entries = (entries & valid).fillna(False)
        exits = (exits & valid).fillna(False)
        return Signals(entries=entries, exits=exits)
