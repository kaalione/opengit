"""Backtest engine: anti-cheating execution, conservative costs, honest metrics."""

from .backtest import BacktestResult, run_backtest
from .costs import CostModel
from .metrics import Metrics, compute_metrics, sharpe_ratio, sortino_ratio
from .report import render_report

__all__ = [
    "BacktestResult",
    "CostModel",
    "Metrics",
    "compute_metrics",
    "render_report",
    "run_backtest",
    "sharpe_ratio",
    "sortino_ratio",
]
