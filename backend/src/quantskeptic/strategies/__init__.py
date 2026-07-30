"""Strategies.

Every strategy emits signals with as-of-CLOSE semantics and must be causal
(no look-ahead); the engine re-verifies this on every run.
"""

from .base import Signals, Strategy
from .momentum import MomentumStrategy
from .rsi_mean_reversion import RsiMeanReversionStrategy
from .sma_crossover import SmaCrossoverStrategy

STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    "sma": SmaCrossoverStrategy,
    "rsi": RsiMeanReversionStrategy,
    "momentum": MomentumStrategy,
}

__all__ = [
    "Signals",
    "Strategy",
    "SmaCrossoverStrategy",
    "RsiMeanReversionStrategy",
    "MomentumStrategy",
    "STRATEGY_REGISTRY",
]
