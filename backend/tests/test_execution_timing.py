"""HONESTY TEST (a): no same-bar-close execution can ever happen.

Signals are decided at bar T's close; the only legal fill is bar T+1's open
(plus adverse slippage). These tests construct data where opens and closes
are unmistakably different, force signals at known bars, and assert the
recorded fills are exactly the next bar's open — never the signal bar's
close, and never the signal bar's open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantskeptic.engine import CostModel, run_backtest
from quantskeptic.strategies.base import Signals, Strategy

from conftest import make_ohlcv


class ScriptedStrategy(Strategy):
    """Emits signals at fixed bar positions — lets tests pin exact timing."""

    name = "scripted"

    def __init__(self, entry_bars: list[int], exit_bars: list[int]) -> None:
        super().__init__(entry_bars=tuple(entry_bars), exit_bars=tuple(exit_bars))
        self.entry_bars = entry_bars
        self.exit_bars = exit_bars

    def generate_signals(self, df: pd.DataFrame) -> Signals:
        entries = pd.Series(False, index=df.index)
        exits = pd.Series(False, index=df.index)
        for b in self.entry_bars:
            if b < len(df):
                entries.iloc[b] = True
        for b in self.exit_bars:
            if b < len(df):
                exits.iloc[b] = True
        return Signals(entries=entries, exits=exits)


def distinct_open_close_data(n: int = 60) -> pd.DataFrame:
    """OHLCV where every close differs hugely from every open, so a fill at
    any close (same-bar OR next-bar) is unmistakable."""
    df = make_ohlcv(n=n, seed=3)
    open_ = np.linspace(100.0, 160.0, n)  # opens: 100..160
    close = open_ + 50.0  # closes: always open + 50 — a huge, unique offset
    high = close + 5.0
    low = open_ - 5.0
    out = pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.full(n, 100.0),
        },
        index=df.index,
    )
    out.attrs.update(df.attrs)
    return out


def test_fill_is_exactly_next_bar_open_plus_adverse_slippage():
    df = distinct_open_close_data()
    t_entry, t_exit = 10, 20
    strat = ScriptedStrategy(entry_bars=[t_entry], exit_bars=[t_exit])
    costs = CostModel()  # realistic defaults
    result = run_backtest(df, strat, costs=costs, verify_causality=False)

    trades = result.trades
    assert len(trades) == 1
    trade = trades.iloc[0]

    # Fill happens at T+1, never at T.
    assert trade["entry_time"] == df.index[t_entry + 1]
    assert trade["exit_time"] == df.index[t_exit + 1]

    slip = costs.slippage_fractions(df)
    expected_entry = df["open"].iloc[t_entry + 1] * (1 + slip.iloc[t_entry + 1])
    expected_exit = df["open"].iloc[t_exit + 1] * (1 - slip.iloc[t_exit + 1])
    assert trade["entry_fill"] == pytest.approx(expected_entry, rel=1e-9)
    assert trade["exit_fill"] == pytest.approx(expected_exit, rel=1e-9)

    # And it is unmistakably NOT any close: closes are offset +50 from opens.
    all_closes = set(np.round(df["close"].to_numpy(), 6))
    assert round(trade["raw_entry_open"], 6) not in all_closes
    assert round(trade["raw_exit_open"], 6) not in all_closes


def test_same_bar_close_fill_would_be_detected():
    """If the engine ever cheated by filling at the signal bar's close, the
    entry price would sit ~50 above the legal next-bar open. Assert the fill
    is within slippage distance of the next-bar open and far from the
    signal bar's close."""
    df = distinct_open_close_data()
    t = 15
    strat = ScriptedStrategy(entry_bars=[t], exit_bars=[40])
    costs = CostModel()
    result = run_backtest(df, strat, costs=costs, verify_causality=False)
    trade = result.trades.iloc[0]

    slip = costs.slippage_fractions(df)
    legal_fill = df["open"].iloc[t + 1] * (1 + slip.iloc[t + 1])
    cheat_price_same_bar_close = df["close"].iloc[t]
    assert trade["entry_fill"] == pytest.approx(legal_fill, rel=1e-9)
    assert abs(trade["entry_fill"] - cheat_price_same_bar_close) > 40.0


def test_signal_on_last_bar_never_fills():
    """A same-bar engine would happily fill a last-bar signal at its close.
    An honest next-bar-open engine cannot: there is no next open."""
    df = distinct_open_close_data()
    strat = ScriptedStrategy(entry_bars=[len(df) - 1], exit_bars=[])
    result = run_backtest(df, strat, verify_causality=False)
    assert len(result.trades) == 0


def test_entry_signal_cannot_use_its_own_bar_price_move():
    """A close spike at bar T that triggers a signal must not be captured.

    Bar T closes at a huge spike; bar T+1 opens back at the pre-spike level.
    An honest engine buys at T+1's open (no spike profit). A same-bar-close
    engine would buy at the spiked close. Assert the entry fill reflects the
    reverted open."""
    df = make_ohlcv(n=50, seed=11)
    t = 25
    df.loc[df.index[t], "close"] = df["close"].iloc[t] * 2.0  # spike
    df.loc[df.index[t], "high"] = max(df["high"].iloc[t], df["close"].iloc[t])
    # T+1 opens back at the unspiked level (already true from fixture).
    strat = ScriptedStrategy(entry_bars=[t], exit_bars=[45])
    result = run_backtest(df, strat, verify_causality=False)
    trade = result.trades.iloc[0]
    assert trade["raw_entry_open"] == pytest.approx(df["open"].iloc[t + 1])
    assert trade["raw_entry_open"] < df["close"].iloc[t] / 1.5
