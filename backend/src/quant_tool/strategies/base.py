"""Strategy base class.

Signal timing contract (matches the engine's anti-cheating rule):

``entries[T] == True`` means "at bar T's CLOSE, the entry condition is met".
The engine — not the strategy — turns that into a fill at bar T+1's OPEN.
Strategies must never try to time their own fills, and their indicators must
pass the leakage test (see ``quant_tool.indicators.leakage``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Strategy(ABC):
    """A parameterizable signal generator. Long-only for now."""

    #: Registry key and display name, e.g. "sma_crossover".
    name: str

    @property
    @abstractmethod
    def params(self) -> dict[str, float | int]:
        """The strategy's current parameter values (for reports/trial counting)."""

    @abstractmethod
    def indicators(self, ohlcv: pd.DataFrame) -> dict[str, pd.Series]:
        """Every indicator series the strategy uses, keyed by name.

        Exposed separately so (a) the leakage test can probe each one and
        (b) the live advisory panel can display current indicator state.
        """

    @abstractmethod
    def generate_signals(self, ohlcv: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        """Return ``(entries, exits)`` boolean Series evaluated on bar closes."""

    def describe(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({p})"
