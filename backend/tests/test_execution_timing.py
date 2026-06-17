"""ANTI-CHEAT TEST (a): no same-bar-close execution can ever happen.

A signal decided on bar T's CLOSE must be filled on bar T+1's OPEN. This test
fails if execution ever fills on the same bar that produced the signal, or if it
fills at the close instead of the next open — the two classic look-ahead leaks.
"""

from __future__ import annotations

import numpy as np
import pytest

from quantlab.config import CostConfig
from quantlab.engine.backtest import FILL_PRICE_BASIS, run_backtest
from tests.conftest import FixedSignalStrategy


def _zero_cost() -> CostConfig:
    # Costs off ONLY so fill prices are exact for the assertion. Allowed via the
    # explicit unrealistic flag — never a silent default.
    return CostConfig(fee_per_side=0.0, slippage_atr_mult=0.0, slippage_floor=0.0, allow_zero_cost=True)


def test_fill_happens_on_next_bar_open_not_signal_bar_close(ohlcv):
    df = ohlcv
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    entry_bar, exit_bar = 50, 55
    entries[entry_bar] = True   # decision made on CLOSE of bar 50
    exits[exit_bar] = True      # decision made on CLOSE of bar 55

    result = run_backtest(
        df,
        FixedSignalStrategy(entries, exits),
        symbol="SYN",
        timeframe="1d",
        periods_per_year=365,
        cost=_zero_cost(),
    )

    assert result.fill_price_basis == FILL_PRICE_BASIS == "next_bar_open"
    assert len(result.trades) == 1
    tr = result.trades.iloc[0]

    # Filled on the NEXT bar...
    assert tr["entry_time"] == df.index[entry_bar + 1]
    assert tr["exit_time"] == df.index[exit_bar + 1]

    # ...at that bar's OPEN, never the signal bar's close.
    assert tr["entry_price"] == pytest.approx(df["open"].iloc[entry_bar + 1])
    assert tr["exit_price"] == pytest.approx(df["open"].iloc[exit_bar + 1])

    # The cheating values must NOT appear: same-bar close fill would equal these.
    assert tr["entry_price"] != pytest.approx(df["close"].iloc[entry_bar])
    assert tr["exit_price"] != pytest.approx(df["close"].iloc[exit_bar])


def test_signals_are_shifted_forward_exactly_one_bar(ohlcv):
    df = ohlcv
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    entries[10] = True

    result = run_backtest(
        df,
        FixedSignalStrategy(entries, exits),
        symbol="SYN",
        timeframe="1d",
        periods_per_year=365,
        cost=_zero_cost(),
    )
    # The executable signal is one bar later than the decision bar.
    assert bool(result.exec_entries.iloc[10]) is False
    assert bool(result.exec_entries.iloc[11]) is True
    # And the price array used for fills is the OPEN series.
    assert result.fill_price.equals(df["open"])


def test_signal_on_final_bar_cannot_execute(ohlcv):
    """A signal on the very last bar has no next bar — it must never fill."""
    df = ohlcv
    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)
    entries[n - 1] = True  # nothing after it

    result = run_backtest(
        df,
        FixedSignalStrategy(entries, exits),
        symbol="SYN",
        timeframe="1d",
        periods_per_year=365,
        cost=_zero_cost(),
    )
    assert len(result.trades) == 0
