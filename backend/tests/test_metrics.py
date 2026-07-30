"""Metrics math against hand-computed values, plus the sample-size guard."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantskeptic.engine.metrics import (
    avg_drawdown_recovery_bars,
    compute_metrics,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)


def _equity(values, start="2022-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="D", tz="UTC")
    return pd.Series(list(values), index=idx, dtype=float)


def test_sharpe_hand_computed():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.007])
    ppy = 365.0
    expected = r.mean() / r.std(ddof=1) * math.sqrt(ppy)
    idx = pd.date_range("2022-01-01", periods=6, freq="D", tz="UTC")
    equity = pd.Series(10_000 * (1 + r).cumprod().to_numpy(), index=idx[1:])
    equity = pd.concat([pd.Series([10_000.0], index=[idx[0]]), equity])
    got = sharpe_ratio(equity.pct_change().dropna(), ppy)
    assert got == pytest.approx(float(expected), rel=1e-9)


def test_sharpe_with_nonzero_risk_free_is_lower():
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0.001, 0.01, 500))
    assert sharpe_ratio(r, 365, risk_free_rate=0.05) < sharpe_ratio(r, 365, 0.0)


def test_sharpe_none_when_undefined():
    assert sharpe_ratio(pd.Series([0.01]), 365) is None
    assert sharpe_ratio(pd.Series([0.0, 0.0, 0.0]), 365) is None  # zero std


def test_sortino_hand_computed():
    r = pd.Series([0.02, -0.01, 0.03, -0.02, 0.01])
    ppy = 252.0
    downside = np.minimum(r, 0.0)
    dd = math.sqrt(float((downside**2).mean()))
    expected = r.mean() / dd * math.sqrt(ppy)
    assert sortino_ratio(r, ppy) == pytest.approx(float(expected), rel=1e-9)


def test_sortino_none_without_downside():
    assert sortino_ratio(pd.Series([0.01, 0.02, 0.005]), 365) is None


def test_max_drawdown_hand_computed():
    eq = _equity([100, 120, 90, 95, 130, 65, 130])
    # Peak 120 -> trough 90 is -25%; peak 130 -> 65 is -50% (the max).
    assert max_drawdown(eq) == pytest.approx(-0.5)


def test_avg_recovery_hand_computed():
    # Peak at bar1 (110); dd bars 2-3; recovered at bar 4 -> 3 bars from peak.
    eq = _equity([100, 110, 105, 108, 115, 120])
    avg, ongoing = avg_drawdown_recovery_bars(eq)
    assert avg == pytest.approx(3.0)
    assert ongoing is False


def test_ongoing_drawdown_reported_not_hidden():
    eq = _equity([100, 120, 110, 105])
    avg, ongoing = avg_drawdown_recovery_bars(eq)
    assert ongoing is True
    assert avg is None  # no COMPLETED recoveries — not guessed


def _trades(n_closed: int, pnl: float = 10.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "net_pnl": [pnl] * n_closed,
            "gross_pnl": [pnl + 2] * n_closed,
            "fees": [1.0] * n_closed,
            "slippage_cost": [1.0] * n_closed,
            "status": ["closed"] * n_closed,
        }
    )


def _metrics(n_closed: int, min_trades: int = 30):
    eq = _equity(np.linspace(10_000, 11_000, 50))
    pos = pd.Series([True] * 25 + [False] * 25, index=eq.index)
    return compute_metrics(
        eq, _trades(n_closed), pos, periods_per_year=365.0,
        risk_free_rate=0.0, min_trades=min_trades, label="net",
    )


def test_sample_size_guard_leads_verdict_below_threshold():
    m = _metrics(n_closed=7)
    assert m.low_sample is True
    verdict = m.sample_size_verdict()
    assert verdict.lstrip("⚠ ").startswith("N TOO SMALL TO TRUST")
    assert "no statistical power" in verdict


def test_sample_size_guard_clears_at_threshold():
    m = _metrics(n_closed=30)
    assert m.low_sample is False
    assert "TOO SMALL" not in m.sample_size_verdict()


def test_sample_size_threshold_configurable():
    assert _metrics(n_closed=7, min_trades=5).low_sample is False


def test_win_rate_profit_factor_exposure():
    trades = pd.DataFrame(
        {
            "net_pnl": [10.0, -5.0, 20.0, -5.0],
            "gross_pnl": [12.0, -3.0, 22.0, -3.0],
            "fees": [1.0] * 4,
            "slippage_cost": [1.0] * 4,
            "status": ["closed"] * 4,
        }
    )
    eq = _equity(np.linspace(10_000, 10_020, 10))
    pos = pd.Series([True] * 4 + [False] * 6, index=eq.index)
    m = compute_metrics(eq, trades, pos, 365.0, 0.0, 3, label="net")
    assert m.win_rate == pytest.approx(0.5)
    assert m.profit_factor == pytest.approx(30.0 / 10.0)
    assert m.exposure == pytest.approx(0.4)
    assert m.n_closed_trades == 4


def test_risk_free_rate_recorded_on_metrics():
    m = _metrics(n_closed=30)
    assert m.risk_free_rate == 0.0  # stated, not implicit
