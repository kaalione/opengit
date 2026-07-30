"""SMA crossover: long when the fast SMA crosses above the slow SMA."""

from __future__ import annotations

import pandas as pd

from ..indicators import sma
from .base import Strategy


class SmaCrossover(Strategy):
    """Enter on fast-over-slow cross, exit on fast-under-slow cross."""

    name = "sma_crossover"

    def __init__(self, fast: int = 20, slow: int = 50) -> None:
        if fast >= slow:
            raise ValueError(f"fast ({fast}) must be < slow ({slow})")
        self.fast = fast
        self.slow = slow

    @property
    def params(self) -> dict[str, int]:
        return {"fast": self.fast, "slow": self.slow}

    def indicators(self, ohlcv: pd.DataFrame) -> dict[str, pd.Series]:
        close = ohlcv["close"]
        return {
            f"sma_{self.fast}": sma(close, self.fast),
            f"sma_{self.slow}": sma(close, self.slow),
        }

    def generate_signals(self, ohlcv: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        ind = self.indicators(ohlcv)
        fast, slow = ind[f"sma_{self.fast}"], ind[f"sma_{self.slow}"]
        above = fast > slow
        below = fast < slow
        # Cross events; comparisons with NaN are False, so warm-up bars never signal.
        entries = above & ~above.shift(1, fill_value=False)
        exits = below & ~below.shift(1, fill_value=False)
        return entries.astype(bool), exits.astype(bool)
