"""SMA crossover strategy."""

from __future__ import annotations

import pandas as pd

from ..indicators import sma
from .base import Signals, Strategy


class SmaCrossoverStrategy(Strategy):
    """Long when the fast SMA crosses above the slow SMA; flat on cross below.

    Both SMAs are causal; the cross test compares bar T against bar T-1
    (``shift(1)`` looks backward only).
    """

    name = "sma"

    def __init__(self, fast: int = 20, slow: int = 50) -> None:
        if fast >= slow:
            raise ValueError("fast period must be < slow period")
        super().__init__(fast=fast, slow=slow)
        self.fast = fast
        self.slow = slow

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        fast = sma(df["close"], self.fast)
        slow = sma(df["close"], self.slow)
        above = fast > slow
        prev_above = above.shift(1, fill_value=False)
        # NaN warm-up compares as False on both sides -> no signal.
        entries = above & ~prev_above & slow.notna()
        exits = ~above & prev_above & slow.notna()
        return Signals(entries=entries, exits=exits)
