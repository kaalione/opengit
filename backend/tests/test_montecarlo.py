"""Monte Carlo: sequence preservation, reproducibility, honest labelling."""

from __future__ import annotations

import numpy as np
import pytest

from quantlab.engine.backtest import run_backtest
from quantlab.montecarlo.bootstrap import (
    run_monte_carlo_block,
    run_monte_carlo_iid_trades,
    stationary_block_indices,
)
from quantlab.strategies import SmaCrossover
from tests.conftest import make_ohlcv


def test_block_sampler_preserves_contiguity():
    pool = np.arange(100)
    rng = np.random.default_rng(0)
    big_block = stationary_block_indices(pool, 5000, mean_block=50.0, rng=rng)
    rng2 = np.random.default_rng(0)
    small_block = stationary_block_indices(pool, 5000, mean_block=1.0, rng=rng2)

    frac_consec_big = np.mean((big_block[1:] - big_block[:-1]) % 100 == 1)
    frac_consec_small = np.mean((small_block[1:] - small_block[:-1]) % 100 == 1)

    # Large mean block -> mostly contiguous (streaks preserved).
    assert frac_consec_big > 0.85
    # mean_block == 1 -> essentially i.i.d. picks (streaks destroyed).
    assert frac_consec_small < 0.15


def test_block_sampler_indices_are_in_pool_and_right_length():
    pool = np.arange(5, 25)
    rng = np.random.default_rng(3)
    out = stationary_block_indices(pool, 200, 8.0, rng)
    assert len(out) == 200
    assert set(np.unique(out)).issubset(set(pool.tolist()))


def test_block_bootstrap_is_reproducible_with_seed():
    df = make_ohlcv(n=400, seed=2)
    strat = SmaCrossover(20, 50)
    kw = dict(symbol="SYN", timeframe="1d", periods_per_year=365, n_runs=100, seed=99)
    a = run_monte_carlo_block(df, strat, **kw)
    b = run_monte_carlo_block(df, strat, **kw)
    assert np.array_equal(a.total_returns, b.total_returns)
    assert np.array_equal(a.drawdowns, b.drawdowns)
    assert a.seed == 99


def test_block_bootstrap_summary_is_well_formed():
    df = make_ohlcv(n=400, seed=4)
    mc = run_monte_carlo_block(df, SmaCrossover(20, 50), symbol="SYN", timeframe="1d",
                               periods_per_year=365, n_runs=200, seed=1)
    p = mc.return_percentiles
    assert p[5] <= p[25] <= p[50] <= p[75] <= p[95]
    assert 0.0 <= mc.prob_of_loss <= 1.0
    assert mc.worst_case_drawdown <= 0.0
    assert mc.method == "block_bootstrap"
    assert mc.optimistic_warning is None


def test_iid_trade_shuffle_is_labelled_optimistic():
    df = make_ohlcv(n=500, seed=6)
    res = run_backtest(df, SmaCrossover(20, 50), symbol="SYN", timeframe="1d", periods_per_year=365)
    if len(res.trades) < 2:
        pytest.skip("not enough trades on this synthetic series")
    mc = run_monte_carlo_iid_trades(res, n_runs=300, seed=1)
    assert mc.method == "iid_trade_shuffle"
    assert mc.optimistic_warning is not None
    assert "OPTIMISTIC" in mc.optimistic_warning


def test_iid_requires_at_least_two_trades():
    df = make_ohlcv(n=120, seed=8)
    # A never-triggering strategy: impossible RSI threshold via huge windows.
    res = run_backtest(df, SmaCrossover(50, 100), symbol="SYN", timeframe="1d", periods_per_year=365)
    if len(res.trades) >= 2:
        pytest.skip("this synthetic series happened to trade; not exercising the guard")
    with pytest.raises(ValueError):
        run_monte_carlo_iid_trades(res, n_runs=10, seed=1)
