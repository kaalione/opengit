"""Walk-forward / OOS validation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from quantlab.strategies import SmaCrossover
from quantlab.validation.trials import TrialRegistry
from quantlab.validation.walk_forward import (
    DEFAULT_GRIDS,
    WalkForwardResult,
    run_walk_forward,
)
from tests.conftest import make_ohlcv


def test_split_is_chronological_and_headline_is_oos():
    df = make_ohlcv(n=1000, seed=11)
    wf = run_walk_forward(
        df, SmaCrossover, DEFAULT_GRIDS["sma"],
        symbol="SYN", timeframe="1d", periods_per_year=365, oos_fraction=0.3,
    )
    # OOS starts exactly at the 70% boundary.
    assert wf.oos_start == df.index[int(1000 * 0.7)]
    # The chosen params come from the grid.
    assert wf.best_params["fast"] in DEFAULT_GRIDS["sma"]["fast"]
    assert wf.best_params["slow"] in DEFAULT_GRIDS["sma"]["slow"]
    assert wf.best_params["fast"] < wf.best_params["slow"]
    # By default the headline is OOS, not optimistic.
    assert wf.headline_is_optimistic is False


def test_oos_metrics_only_count_oos_trades():
    df = make_ohlcv(n=1000, seed=12)
    wf = run_walk_forward(
        df, SmaCrossover, DEFAULT_GRIDS["sma"],
        symbol="SYN", timeframe="1d", periods_per_year=365, oos_fraction=0.3,
    )
    all_trades = wf.full_result.trades
    oos_trades = all_trades[all_trades["entry_time"] >= wf.oos_start]
    assert wf.oos_metrics.n_trades == len(oos_trades)
    # IS + OOS trade counts partition the full set (entries fall in exactly one).
    assert wf.is_metrics.n_trades + wf.oos_metrics.n_trades == len(all_trades)


def test_in_sample_only_is_flagged_optimistic():
    df = make_ohlcv(n=800, seed=13)
    wf = run_walk_forward(
        df, SmaCrossover, DEFAULT_GRIDS["sma"],
        symbol="SYN", timeframe="1d", periods_per_year=365, in_sample_only=True,
    )
    assert wf.headline_is_optimistic is True


def test_trials_recorded_to_registry(tmp_path):
    df = make_ohlcv(n=800, seed=14)
    reg = TrialRegistry(trials_dir=tmp_path)
    run_walk_forward(
        df, SmaCrossover, DEFAULT_GRIDS["sma"],
        symbol="SYN", timeframe="1d", periods_per_year=365, trial_registry=reg,
    )
    # SMA grid has 15 valid configs (16 minus fast==slow==50).
    assert reg.count("sma_crossover", "SYN", "1d") == 15


def test_divergence_flag_fires_when_oos_edge_collapses():
    # Construct returns where IS is strongly positive and OOS is negative.
    idx = pd.date_range("2020-01-01", periods=200, freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    is_ret = rng.normal(0.012, 0.02, 140)
    oos_ret = rng.normal(-0.010, 0.02, 60)
    returns = pd.Series(np.concatenate([is_ret, oos_ret]), index=idx)

    wf = WalkForwardResult(
        symbol="x", timeframe="1d", strategy_name="s", best_params={},
        oos_start=idx[140], is_metrics=None, oos_metrics=None,
        in_sample_only=False, headline_is_optimistic=False, n_configs_this_run=1,
        divergence_threshold=0.5, deflated=None,
        full_result=SimpleNamespace(returns=returns),
    )
    assert wf.is_sharpe_pp > 0
    assert wf.oos_sharpe_pp < 0
    assert wf.likely_overfit_by_oos is True


def test_divergence_flag_quiet_when_oos_holds_up():
    idx = pd.date_range("2020-01-01", periods=200, freq="D", tz="UTC")
    rng = np.random.default_rng(1)
    ret = rng.normal(0.011, 0.02, 200)  # consistent edge throughout
    returns = pd.Series(ret, index=idx)
    wf = WalkForwardResult(
        symbol="x", timeframe="1d", strategy_name="s", best_params={},
        oos_start=idx[140], is_metrics=None, oos_metrics=None,
        in_sample_only=False, headline_is_optimistic=False, n_configs_this_run=1,
        divergence_threshold=0.5, deflated=None,
        full_result=SimpleNamespace(returns=returns),
    )
    assert wf.likely_overfit_by_oos is False
