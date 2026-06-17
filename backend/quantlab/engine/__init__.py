"""Backtest engine: enforces the anti-cheating rules and runs vectorbt."""

from quantlab.engine.backtest import BacktestResult, run_backtest
from quantlab.engine.costs import compute_slippage_fraction

__all__ = ["BacktestResult", "run_backtest", "compute_slippage_fraction"]
