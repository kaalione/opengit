"""Overfitting defense: walk-forward/OOS, trial counting, deflated Sharpe.

Treated as first-class. A backtest of a tuned strategy on the data it was tuned
on is the single most common way this kind of tool lies; this package exists to
catch that.
"""

from quantlab.validation.deflated_sharpe import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
)
from quantlab.validation.trials import TrialRegistry
from quantlab.validation.walk_forward import (
    WalkForwardResult,
    run_walk_forward,
)

__all__ = [
    "DeflatedSharpeResult",
    "deflated_sharpe_ratio",
    "expected_max_sharpe",
    "probabilistic_sharpe_ratio",
    "TrialRegistry",
    "WalkForwardResult",
    "run_walk_forward",
]
