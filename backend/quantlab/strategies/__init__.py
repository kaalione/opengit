"""Strategies. Each strategy's indicators must pass the leakage test."""

from quantlab.strategies.base import Signals, Strategy
from quantlab.strategies.momentum import Momentum
from quantlab.strategies.rsi_reversion import RsiMeanReversion
from quantlab.strategies.sma_crossover import SmaCrossover

#: Registry used by the CLI and walk-forward tooling.
STRATEGIES: dict[str, type[Strategy]] = {
    "sma": SmaCrossover,
    "rsi": RsiMeanReversion,
    "momentum": Momentum,
}

__all__ = ["Signals", "Strategy", "SmaCrossover", "RsiMeanReversion", "Momentum", "STRATEGIES"]
