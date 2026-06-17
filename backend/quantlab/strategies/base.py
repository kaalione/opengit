"""The base Strategy contract.

A strategy turns an OHLCV frame into entry/exit signals **decided on each bar's
close**. It does NOT know anything about execution timing, fees, or slippage —
those belong to the engine, which deliberately delays every fill to the next
bar's open. Keeping that boundary clean is what lets the engine *prove* there is
no look-ahead regardless of what a strategy does.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Iterable

import pandas as pd

from quantlab.indicators.base import IndicatorFn


@dataclass(frozen=True)
class Signals:
    """Boolean entry/exit Series, indexed by the bar on whose CLOSE they're decided.

    The engine is responsible for shifting these to the NEXT bar for execution.
    The strategy must never shift them itself.
    """

    entries: pd.Series
    exits: pd.Series

    def __post_init__(self) -> None:
        if not self.entries.index.equals(self.exits.index):
            raise ValueError("entries and exits must share an index")


class Strategy(abc.ABC):
    """Base class for all strategies."""

    #: Stable identifier, used in reports/cache and trial counting.
    name: str = "strategy"

    @abc.abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> Signals:
        """Return entry/exit signals decided on each bar's close.

        Implementations MUST use only data up to and including bar T when
        producing the signal at T. The leakage test enforces this on the
        underlying indicators.
        """

    def indicators(self) -> Iterable[tuple[str, IndicatorFn]]:
        """Named indicator functions this strategy relies on.

        The test-suite runs :func:`assert_no_leakage` on each. Override to expose
        a strategy's indicators for leakage checking.
        """
        return ()

    def params(self) -> dict:
        """Return the strategy's parameters (for reporting / trial counting)."""
        return {}
