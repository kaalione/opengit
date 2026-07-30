"""Strategies: a base class plus parameterizable examples."""

from .base import Strategy
from .momentum import TimeSeriesMomentum
from .rsi_mean_reversion import RsiMeanReversion
from .sma_crossover import SmaCrossover

STRATEGY_REGISTRY: dict[str, type[Strategy]] = {
    SmaCrossover.name: SmaCrossover,
    RsiMeanReversion.name: RsiMeanReversion,
    TimeSeriesMomentum.name: TimeSeriesMomentum,
}

__all__ = [
    "STRATEGY_REGISTRY",
    "Strategy",
    "SmaCrossover",
    "RsiMeanReversion",
    "TimeSeriesMomentum",
]
