"""Slippage must ALWAYS hurt, never help, and never be zero (unless opted out)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_tool.engine import CostConfig, run_backtest, slippage_fractions

from conftest import make_ohlcv


def test_slippage_fraction_respects_floor_and_positivity():
    df = make_ohlcv(n=200, seed=21)
    costs = CostConfig()
    frac = slippage_fractions(df, costs)
    assert (frac >= costs.slippage_floor).all()
    assert (frac > 0).all()
    # volatility-aware: on this data the ATR term must bind somewhere,
    # otherwise the model degenerates to a flat percentage
    assert (frac > costs.slippage_floor).any()


def test_slippage_scales_with_volatility():
    calm = make_ohlcv(n=200, seed=3)
    costs = CostConfig()
    # Same geometry, 5x the range -> ATR-driven slippage must be larger on average.
    wild = calm.copy()
    mid = (calm["high"] + calm["low"]) / 2
    wild["high"] = mid + (calm["high"] - mid) * 5
    wild["low"] = mid - (mid - calm["low"]) * 5
    assert slippage_fractions(wild, costs).mean() > slippage_fractions(calm, costs).mean()


def test_slippage_moves_every_fill_against_the_trader():
    """Buy fills strictly above the raw open, sell fills strictly below —
    for EVERY trade, never accidentally in the trader's favor."""
    df = make_ohlcv(n=400, seed=17)
    rng = np.random.default_rng(2)
    entries = pd.Series(rng.random(len(df)) < 0.1, index=df.index)
    exits = pd.Series(rng.random(len(df)) < 0.1, index=df.index)
    result = run_backtest(df, entries, exits, costs=CostConfig())
    closed = result.trades[result.trades["status"] == "closed"]
    assert len(closed) >= 10
    assert (closed["fill_entry_price"] > closed["raw_entry_price"]).all()
    assert (closed["fill_exit_price"] < closed["raw_exit_price"]).all()
    assert (closed["slippage_cost"] > 0).all()


def test_unrealistic_mode_zeroes_slippage_but_is_loudly_labelled():
    df = make_ohlcv(n=100, seed=1)
    costs = CostConfig(fee_rate=0.0, slippage_floor=0.0, unrealistic=True)
    assert (slippage_fractions(df, costs) == 0).all()
    assert "UNREALISTIC" in costs.label
