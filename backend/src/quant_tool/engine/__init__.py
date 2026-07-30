"""Honest backtest engine: enforced next-bar-open fills, costs on by default."""

from .backtest import BacktestResult, run_backtest
from .costs import CostConfig
from .slippage import slippage_fractions

__all__ = ["BacktestResult", "CostConfig", "run_backtest", "slippage_fractions"]
