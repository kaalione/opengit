"""Cost-model honesty: costs on by default, slippage always adverse and
volatility-aware, fees and slippage logged separately per trade."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantskeptic.engine import CostModel, run_backtest
from quantskeptic.errors import UnrealisticCostsError
from quantskeptic.strategies import SmaCrossoverStrategy

from conftest import make_ohlcv


# --- Rule: zero-cost impossible without explicit flag ------------------------

def test_zero_fees_refused_without_flag():
    with pytest.raises(UnrealisticCostsError):
        CostModel(fees=0.0)


def test_zero_slippage_floor_refused_without_flag():
    with pytest.raises(UnrealisticCostsError):
        CostModel(slippage_floor=0.0)


def test_negative_costs_always_refused():
    with pytest.raises(UnrealisticCostsError):
        CostModel(fees=-0.001, allow_unrealistic=True)


def test_zero_cost_allowed_only_with_explicit_flag():
    m = CostModel(fees=0.0, slippage_floor=0.0, allow_unrealistic=True)
    assert m.fees == 0.0


def test_costs_on_by_default():
    m = CostModel()
    assert m.fees > 0 and m.slippage_floor > 0


# --- Rule: slippage always hurts, never helps --------------------------------

def test_slippage_adverse_on_every_trade():
    """Across many trades on random data: every entry fill >= raw open,
    every exit fill <= raw open. Slippage can never accidentally help."""
    df = make_ohlcv(n=600, seed=42, vol=0.03)
    strat = SmaCrossoverStrategy(fast=5, slow=15)  # trades often
    result = run_backtest(df, strat)
    trades = result.trades
    assert len(trades) >= 10, "need a meaningful number of trades to test"
    closed = trades[trades["status"] == "closed"]
    assert (closed["entry_fill"] >= closed["raw_entry_open"]).all()
    assert (closed["exit_fill"] <= closed["raw_exit_open"]).all()
    assert (closed["slippage_cost"] > 0).all()


def test_slippage_fraction_never_below_floor_and_never_negative(ohlcv):
    m = CostModel()
    frac = m.slippage_fractions(ohlcv)
    assert (frac >= m.slippage_floor).all()
    assert (frac >= 0).all()


def test_slippage_is_volatility_aware():
    """A high-ATR regime must produce larger slippage fractions than a calm
    one — flat slippage would understate cost exactly when it matters."""
    calm = make_ohlcv(n=300, seed=1, vol=0.005)
    wild = make_ohlcv(n=300, seed=1, vol=0.06)
    m = CostModel()
    calm_frac = m.slippage_fractions(calm).iloc[50:].mean()
    wild_frac = m.slippage_fractions(wild).iloc[50:].mean()
    assert wild_frac > calm_frac * 2


# --- Rule: fees and slippage logged separately, decomposition reconciles -----

def test_per_trade_costs_logged_separately_and_reconcile():
    df = make_ohlcv(n=600, seed=42, vol=0.03)
    result = run_backtest(df, SmaCrossoverStrategy(fast=5, slow=15))
    closed = result.trades[result.trades["status"] == "closed"]
    assert {"gross_pnl", "fees", "slippage_cost", "net_pnl"} <= set(closed.columns)
    assert (closed["fees"] > 0).all()
    # Decomposition: net = gross - fees - slippage (engine asserts this too).
    recon = closed["gross_pnl"] - closed["fees"] - closed["slippage_cost"]
    assert np.allclose(recon, closed["net_pnl"])
    # Totals surface in metrics.
    assert result.net.total_fees == pytest.approx(result.trades["fees"].sum())
    assert result.net.total_slippage == pytest.approx(
        result.trades["slippage_cost"].sum()
    )
