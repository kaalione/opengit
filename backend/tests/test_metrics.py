"""Metrics math, including the annualization-factor guarantee.

The key honesty property: annualization is driven by the provider's
periods_per_year, never a constant. The SAME synthetic return stream must yield
a crypto (365) vs daily-stock (252) Sharpe that differ by exactly sqrt(365/252).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantlab.data.crypto import CcxtProvider
from quantlab.data.stock import TiingoDailyProvider
from quantlab.metrics.core import (
    avg_drawdown_recovery_periods,
    cagr,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)


def test_crypto_vs_stock_sharpe_differ_by_sqrt_365_over_252():
    rng = np.random.default_rng(1)
    returns = pd.Series(rng.normal(0.001, 0.02, 2000))
    s_crypto = sharpe_ratio(returns, periods_per_year=365, risk_free_rate_annual=0.0)
    s_stock = sharpe_ratio(returns, periods_per_year=252, risk_free_rate_annual=0.0)
    assert s_crypto / s_stock == pytest.approx(math.sqrt(365 / 252))


def test_providers_expose_correct_annualization():
    assert CcxtProvider("binance", "1d").periods_per_year == 365
    assert CcxtProvider("binance", "1h").periods_per_year == 365 * 24
    assert TiingoDailyProvider().periods_per_year == 252


def test_max_drawdown_known_series():
    eq = pd.Series([100, 110, 99, 121], dtype=float)
    # cummax = [100,110,110,121]; worst dd = 99/110 - 1
    assert max_drawdown(eq) == pytest.approx(99 / 110 - 1)


def test_avg_drawdown_recovery_periods_known_series():
    eq = pd.Series([100, 110, 99, 121], dtype=float)
    # Peak at bar 1, underwater at bar 2, recovers at bar 3 -> 2 bars.
    assert avg_drawdown_recovery_periods(eq) == pytest.approx(2.0)


def test_avg_drawdown_recovery_is_nan_when_never_recovered():
    eq = pd.Series([100, 90, 80, 70], dtype=float)  # ends underwater
    assert math.isnan(avg_drawdown_recovery_periods(eq))


def test_cagr_doubling_in_one_year():
    # 366 daily points (365 periods) doubling -> CAGR ~= 100%.
    eq = pd.Series(np.linspace(100, 200, 366))
    assert cagr(eq, periods_per_year=365) == pytest.approx(1.0, abs=1e-9)


def test_sharpe_and_sortino_nan_on_degenerate_input():
    flat = pd.Series([0.0, 0.0, 0.0])
    assert math.isnan(sharpe_ratio(flat, 365))
    # All non-negative -> no downside -> Sortino is inf (positive mean) or nan.
    pos = pd.Series([0.01, 0.0, 0.02, 0.0])
    assert sortino_ratio(pos, 365) == float("inf")


def test_risk_free_rate_lowers_sharpe():
    rng = np.random.default_rng(2)
    returns = pd.Series(rng.normal(0.001, 0.02, 1000))
    s0 = sharpe_ratio(returns, 365, risk_free_rate_annual=0.0)
    s5 = sharpe_ratio(returns, 365, risk_free_rate_annual=0.05)
    assert s5 < s0
