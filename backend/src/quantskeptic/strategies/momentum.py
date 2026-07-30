"""Time-series momentum strategy."""

from __future__ import annotations

import pandas as pd

from ..indicators import roc
from .base import Signals, Strategy


class MomentumStrategy(Strategy):
    """Long when trailing return over ``lookback`` bars exceeds
    ``entry_threshold``; exit when it falls below ``exit_threshold``.

    ``roc`` is a trailing (causal) rate of change.
    """

    name = "momentum"

    def __init__(
        self,
        lookback: int = 90,
        entry_threshold: float = 0.0,
        exit_threshold: float = 0.0,
    ) -> None:
        if entry_threshold < exit_threshold:
            raise ValueError("entry_threshold must be >= exit_threshold")
        super().__init__(
            lookback=lookback,
            entry_threshold=entry_threshold,
            exit_threshold=exit_threshold,
        )
        self.lookback = lookback
        self.entry_threshold = entry_threshold
        self.exit_threshold = exit_threshold

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        momentum = roc(df["close"], self.lookback)
        entries = (momentum > self.entry_threshold).fillna(False).astype(bool)
        exits = (momentum < self.exit_threshold).fillna(False).astype(bool)
        return Signals(entries=entries, exits=exits)
