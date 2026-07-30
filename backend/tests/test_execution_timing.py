"""HONESTY TEST (a): no same-bar-close execution can ever happen.

A signal evaluated at bar T's close must fill at bar T+1's open — never at
bar T's own close, and never at any price the trader could not actually have
gotten. These tests build bars where close[T] and open[T+1] differ wildly, so
any same-bar-close (or same-bar-open) cheat produces a loudly different fill
price and fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_tool.engine import CostConfig, run_backtest

from conftest import make_ohlcv


def _flat_signals(index: pd.Index) -> tuple[pd.Series, pd.Series]:
    return pd.Series(False, index=index), pd.Series(False, index=index)


def _bars_with_gap() -> pd.DataFrame:
    """10 bars; close[4]=100 but open[5]=150 — a violent overnight gap."""
    idx = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    open_ = np.array([100, 101, 102, 103, 100, 150, 151, 152, 120, 121], dtype=float)
    close = np.array([101, 102, 103, 100, 100, 151, 152, 150, 121, 122], dtype=float)
    high = np.maximum(open_, close) + 1
    low = np.minimum(open_, close) - 1
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": np.full(10, 1000.0)},
        index=idx,
    )
    df.attrs["periods_per_year"] = 365.0
    return df


def test_fill_is_next_bar_open_never_same_bar_close():
    df = _bars_with_gap()
    entries, exits = _flat_signals(df.index)
    entries.iloc[4] = True   # signal at bar 4's close (price 100)
    exits.iloc[7] = True     # exit signal at bar 7's close

    result = run_backtest(df, entries, exits, costs=CostConfig(), init_cash=10_000)
    trades = result.trades
    assert len(trades) == 1
    t = trades.iloc[0]

    # The fill must be based on bar 5's open (150), not bar 4's close (100).
    assert t["entry_time"] == df.index[5]
    assert t["raw_entry_price"] == pytest.approx(150.0)
    # With adverse slippage the actual fill is strictly WORSE than the raw open.
    assert t["fill_entry_price"] > 150.0
    # And nowhere near the same-bar close a cheating engine would have used.
    assert abs(t["fill_entry_price"] - 100.0) > 40.0

    # Exit: signal at bar 7's close -> fill at bar 8's open (120), adversely slipped.
    assert t["exit_time"] == df.index[8]
    assert t["raw_exit_price"] == pytest.approx(120.0)
    assert t["fill_exit_price"] < 120.0


def test_signal_on_final_bar_never_fills():
    """The next open doesn't exist yet, so the trade must not happen."""
    df = _bars_with_gap()
    entries, exits = _flat_signals(df.index)
    entries.iloc[-1] = True
    result = run_backtest(df, entries, exits, costs=CostConfig())
    assert len(result.trades) == 0
    assert float(result.equity_curve.iloc[-1]) == pytest.approx(result.init_cash)


def test_every_fill_lands_on_next_bar_open(ohlcv):
    """Property test over many random trades: every entry/exit fill is anchored
    to the open of the bar AFTER its signal, for every trade."""
    rng = np.random.default_rng(3)
    entries = pd.Series(rng.random(len(ohlcv)) < 0.08, index=ohlcv.index)
    exits = pd.Series(rng.random(len(ohlcv)) < 0.08, index=ohlcv.index)
    result = run_backtest(ohlcv, entries, exits, costs=CostConfig())
    trades = result.trades[result.trades["status"] == "closed"]
    assert len(trades) >= 5, "test needs a meaningful number of trades"
    open_by_time = ohlcv["open"]
    for t in trades.itertuples(index=False):
        # raw prices recorded by the engine equal the open of the fill bar
        assert t.raw_entry_price == pytest.approx(open_by_time.loc[t.entry_time])
        assert t.raw_exit_price == pytest.approx(open_by_time.loc[t.exit_time])
        # a signal can only have come from a bar STRICTLY BEFORE the fill bar
        assert t.entry_time > ohlcv.index[0]


def test_accounting_identity_net_equals_gross_minus_costs(ohlcv):
    """Costs can never silently vanish: net == gross - fees - slippage."""
    rng = np.random.default_rng(11)
    entries = pd.Series(rng.random(len(ohlcv)) < 0.1, index=ohlcv.index)
    exits = pd.Series(rng.random(len(ohlcv)) < 0.1, index=ohlcv.index)
    result = run_backtest(ohlcv, entries, exits, costs=CostConfig())
    closed = result.trades[result.trades["status"] == "closed"]
    recon = closed["gross_pnl"] - closed["fees"] - closed["slippage_cost"]
    assert np.allclose(recon, closed["net_pnl"], rtol=1e-8, atol=1e-6)
    assert result.total_fees > 0
    assert result.total_slippage > 0


def test_zero_cost_backtest_requires_explicit_unrealistic_flag():
    with pytest.raises(ValueError, match="unrealistic"):
        CostConfig(fee_rate=0.0)
    with pytest.raises(ValueError, match="unrealistic"):
        CostConfig(slippage_floor=0.0)
    # Explicit opt-in works, and is what the CLI's --unrealistic flag builds.
    cfg = CostConfig(fee_rate=0.0, slippage_floor=0.0, unrealistic=True)
    assert cfg.unrealistic


def test_negative_costs_always_rejected():
    with pytest.raises(ValueError):
        CostConfig(fee_rate=-0.001, unrealistic=True)
