"""Central defaults.

Every default here is chosen to be CONSERVATIVE: when a value influences how
good a backtest looks, the default errs toward making it look worse, never
better. Change them consciously, per run — not here.
"""

from __future__ import annotations

# --- Costs (realistic costs are ON by default; see engine/costs.py) ---------
DEFAULT_FEES: float = 0.001
"""Fee per side (0.1%), roughly Binance spot taker."""

DEFAULT_SLIPPAGE_ATR_FRACTION: float = 0.05
"""Slippage as a fraction of the previous bar's ATR. Next-bar-open fills land
on some of the most volatile prints of the session, so slippage scales with
volatility instead of being a flat optimistic constant."""

DEFAULT_SLIPPAGE_FLOOR: float = 0.0005
"""Minimum slippage per fill (~0.05% of price), even in calm markets."""

DEFAULT_ATR_PERIOD: int = 14

# --- Statistics --------------------------------------------------------------
DEFAULT_RISK_FREE_RATE: float = 0.0
"""Annual risk-free rate used in Sharpe/Sortino. Stated explicitly on every
report — never left implicit."""

MIN_TRADES_FOR_CONFIDENCE: int = 30
"""Below this many CLOSED trades, every verdict must lead with a
'N too small to trust' warning. Configurable per run."""

# --- Backtest ----------------------------------------------------------------
DEFAULT_INIT_CASH: float = 10_000.0

DISCLAIMER: str = (
    "DISCLAIMER: Backtested results do NOT predict future returns. "
    "This is not financial advice. This tool performs analysis only and "
    "never places orders."
)
