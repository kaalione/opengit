"""Strategy base class.

SIGNAL TIMING CONTRACT (the anti-cheating core):

- ``generate_signals(df)`` returns boolean entry/exit Series where the value
  at bar T means "decided at bar T's CLOSE, using data up to and including
  bar T". Strategies do NOT shift for execution.
- The ENGINE shifts every signal by one bar and fills at the NEXT bar's
  OPEN. A strategy never sees, and can never trade at, the price that
  triggered its own signal.
- Signals must be causal: the engine runs a truncation-invariance leakage
  check against every strategy before backtesting it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd


@dataclass
class Signals:
    """Boolean entry/exit series, as-of-close semantics (see module docstring)."""

    entries: pd.Series
    exits: pd.Series

    def validate(self, index: pd.Index) -> None:
        for label, s in (("entries", self.entries), ("exits", self.exits)):
            if not s.index.equals(index):
                raise ValueError(f"{label} index does not match data index")
            if s.dtype != bool:
                raise ValueError(f"{label} must be boolean, got {s.dtype}")


class Strategy(ABC):
    """Base class for all strategies. Long-only in this phase."""

    #: Registry key / display name, set by subclasses.
    name: str = "abstract"

    def __init__(self, **params: object) -> None:
        self.params = params

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> Signals:
        """Compute causal, as-of-close entry/exit signals for ``df``."""

    def describe(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        return f"{self.name}({p})"
