"""SMA crossover: go long when the fast SMA is above the slow SMA.

Entry when fast crosses ABOVE slow; exit when fast crosses BACK BELOW slow. Both
SMAs are trailing (leakage-free); the crossover at bar T uses only T and T-1.
"""

from __future__ import annotations

import pandas as pd

from quantlab.indicators.moving_average import sma
from quantlab.strategies.base import Signals, Strategy


class SmaCrossover(Strategy):
    """Classic fast/slow SMA crossover.

    Args:
        fast: Fast SMA window (bars).
        slow: Slow SMA window (bars). Must be > fast.
    """

    name = "sma_crossover"

    def __init__(self, fast: int = 20, slow: int = 50):
        if fast >= slow:
            raise ValueError("fast window must be strictly less than slow window")
        self.fast = fast
        self.slow = slow

    def params(self) -> dict:
        return {"fast": self.fast, "slow": self.slow}

    def indicators(self):
        return (
            ("sma_fast", lambda d: sma(d, self.fast)),
            ("sma_slow", lambda d: sma(d, self.slow)),
        )

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        fast = sma(df, self.fast)
        slow = sma(df, self.slow)

        is_above = fast > slow
        was_above = is_above.shift(1, fill_value=False)

        # Crossover events, decided on the close of bar T using only T and T-1.
        entries = is_above & ~was_above
        exits = ~is_above & was_above

        # Where either SMA is undefined (NaN window), emit no signal.
        valid = fast.notna() & slow.notna()
        entries = (entries & valid).fillna(False)
        exits = (exits & valid).fillna(False)

        return Signals(entries=entries, exits=exits)
