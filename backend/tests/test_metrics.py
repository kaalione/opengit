"""Metrics math: hand-checked values, annualization honesty, sample-size guard."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quant_tool.metrics import compute_metrics


def _equity(values: list[float], freq: str = "D") -> pd.Series:
    idx = pd.date_range("2022-01-01", periods=len(values), freq=freq, tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def _trades(net_pnls: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", periods=len(net_pnls), freq="D", tz="UTC")
    return pd.DataFrame({
        "entry_time": idx,
        "exit_time": idx + pd.Timedelta(days=1),
        "size": 1.0,
        "raw_entry_price": 100.0,
        "fill_entry_price": 100.1,
        "raw_exit_price": 101.0,
        "fill_exit_price": 100.9,
        "gross_pnl": [p + 0.5 for p in net_pnls],
        "fees": 0.3,
        "slippage_cost": 0.2,
        "net_pnl": net_pnls,
        "status": "closed",
    })


NO_TRADES = _trades([])


def test_cagr_hand_computed():
    # 365 daily periods, 10000 -> 12000 over exactly one crypto year
    eq = _equity(list(np.linspace(10_000, 12_000, 366)))
    m = compute_metrics(eq, NO_TRADES, periods_per_year=365.0)
    assert m.cagr == pytest.approx(0.2, rel=1e-9)


def test_max_drawdown_hand_computed():
    eq = _equity([100, 120, 90, 95, 130, 130, 91])
    m = compute_metrics(eq, NO_TRADES, periods_per_year=365.0)
    # worst peak-to-trough: 130 -> 91 = -30%
    assert m.max_drawdown == pytest.approx(-0.3, rel=1e-9)


def test_drawdown_recovery_time_excludes_unrecovered_episode():
    # episode 1: trough day2 (90), recovered day4 -> 2 days
    # episode 2: still under water at series end -> excluded, not counted as 0
    eq = _equity([100, 120, 90, 95, 130, 130, 91])
    m = compute_metrics(eq, NO_TRADES, periods_per_year=365.0)
    assert m.avg_drawdown_recovery_days == pytest.approx(2.0)


def test_sharpe_hand_computed_zero_rf():
    rng = np.random.default_rng(1)
    rets = rng.normal(0.001, 0.01, 500)
    eq = _equity(list(1000 * np.cumprod(1 + rets)))
    m = compute_metrics(eq, NO_TRADES, periods_per_year=365.0, risk_free_rate=0.0)
    realized = eq.pct_change().dropna()
    expected = realized.mean() / realized.std(ddof=1) * math.sqrt(365.0)
    assert m.sharpe == pytest.approx(expected, rel=1e-9)
    assert m.risk_free_rate == 0.0  # assumption carried on the report


def test_annualization_crypto_vs_stock_sqrt_ratio():
    """The SAME return stream annualized at 365 (crypto) vs 252 (stocks) must
    give Sharpes in EXACTLY the ratio sqrt(365/252). A wrong factor anywhere
    corrupts every ratio, so this is pinned down exactly."""
    rng = np.random.default_rng(8)
    rets = rng.normal(0.0005, 0.012, 400)
    eq = _equity(list(1000 * np.cumprod(1 + rets)))
    crypto = compute_metrics(eq, NO_TRADES, periods_per_year=365.0)
    stock = compute_metrics(eq, NO_TRADES, periods_per_year=252.0)
    assert crypto.sharpe / stock.sharpe == pytest.approx(math.sqrt(365.0 / 252.0), rel=1e-12)
    assert crypto.sortino / stock.sortino == pytest.approx(math.sqrt(365.0 / 252.0), rel=1e-12)


def test_win_rate_and_profit_factor():
    trades = _trades([10.0, -5.0, 20.0, -10.0, 15.0])
    eq = _equity(list(np.linspace(1000, 1030, 50)))
    m = compute_metrics(eq, trades, periods_per_year=365.0)
    assert m.win_rate == pytest.approx(3 / 5)
    assert m.profit_factor == pytest.approx(45.0 / 15.0)
    assert m.trade_count == 5


def test_sample_size_guard_flags_low_n():
    trades = _trades([10.0, -5.0, 20.0])  # 3 trades, far below 30
    eq = _equity(list(np.linspace(1000, 1030, 50)))
    m = compute_metrics(eq, trades, periods_per_year=365.0, min_trades=30)
    assert m.sample_too_small
    assert m.sample_verdict.startswith("N too small to trust")


def test_sample_size_guard_passes_at_threshold():
    trades = _trades([1.0] * 30)
    eq = _equity(list(np.linspace(1000, 1030, 50)))
    m = compute_metrics(eq, trades, periods_per_year=365.0, min_trades=30)
    assert not m.sample_too_small


def test_risk_free_rate_reduces_sharpe():
    rng = np.random.default_rng(4)
    rets = rng.normal(0.001, 0.01, 300)
    eq = _equity(list(1000 * np.cumprod(1 + rets)))
    m0 = compute_metrics(eq, NO_TRADES, periods_per_year=365.0, risk_free_rate=0.0)
    m4 = compute_metrics(eq, NO_TRADES, periods_per_year=365.0, risk_free_rate=0.04)
    assert m4.sharpe < m0.sharpe
