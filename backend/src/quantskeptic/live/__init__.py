"""Live modules: real-trade logging, live-vs-backtest comparison, advisory.

BOUNDARY: everything here is observation and analysis of trades the user
executed MANUALLY elsewhere. Nothing here places, modifies, or cancels
orders — and nothing may be added that does.
"""

from .advisory import SignalState, signal_state
from .comparison import LiveComparison, compare_live_vs_model
from .trade_log import LiveTrade, TradeLog

__all__ = [
    "LiveComparison",
    "LiveTrade",
    "SignalState",
    "TradeLog",
    "compare_live_vs_model",
    "signal_state",
]
