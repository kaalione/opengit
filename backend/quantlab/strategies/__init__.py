"""Strategies. Each strategy's indicators must pass the leakage test.

Only the SMA crossover ships now (one working example, per the build order).
RSI mean-reversion and momentum are on the post-review list.
"""

from quantlab.strategies.base import Signals, Strategy
from quantlab.strategies.sma_crossover import SmaCrossover

__all__ = ["Signals", "Strategy", "SmaCrossover"]
