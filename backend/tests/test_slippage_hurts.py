"""ANTI-CHEAT: slippage always moves the fill AGAINST me, never in my favour.

For a long trade, slippage must raise the buy price and lower the sell price. It
must never accidentally improve a fill. Total slippage cost is therefore strictly
positive whenever any trade occurred.
"""

from __future__ import annotations

import numpy as np

from quantlab.config import CostConfig
from quantlab.engine.backtest import run_backtest
from tests.conftest import FixedSignalStrategy


def test_slippage_moves_every_fill_against_the_trader(ohlcv):
    df = ohlcv
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    for entry_bar in (20, 60, 120, 200, 300):
        entries[entry_bar] = True
        exits[entry_bar + 8] = True

    # Fees off to ISOLATE slippage; slippage on (ATR-based, floored).
    cost = CostConfig(fee_per_side=0.0, slippage_atr_mult=1.0, slippage_floor=0.0005)
    result = run_backtest(
        df,
        FixedSignalStrategy(entries, exits),
        symbol="SYN",
        timeframe="1d",
        periods_per_year=365,
        cost=cost,
    )

    assert len(result.trades) >= 1
    for _, tr in result.trades.iterrows():
        clean_entry = df["open"].loc[tr["entry_time"]]
        clean_exit = df["open"].loc[tr["exit_time"]]
        assert tr["direction"].lower().startswith("long")
        # Bought higher than the clean open (worse for me)...
        assert tr["entry_price"] > clean_entry
        # ...and sold lower than the clean open (worse for me).
        assert tr["exit_price"] < clean_exit

    # Aggregate slippage drag is a real, positive cost.
    assert result.total_slippage > 0

    # And the cost breakdown reconciles exactly: GROSS = NET + FEES + SLIPPAGE.
    reconstructed = result.net_pnl + result.total_fees + result.total_slippage
    assert abs(result.gross_pnl - reconstructed) < 1e-6
