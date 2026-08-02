"""Overfitting defense: walk-forward split discipline, divergence flag,
trial counting, deflated Sharpe."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantskeptic.engine.deflated_sharpe import (
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
)
from quantskeptic.engine.trials import TrialRegistry
from quantskeptic.engine.walkforward import walk_forward
from quantskeptic.strategies import SmaCrossoverStrategy

from conftest import make_ohlcv

GRID = {"fast": [5, 10], "slow": [20, 40]}


def _wf(tmp_path, n=700, seed=21, **kwargs):
    df = make_ohlcv(n=n, seed=seed, vol=0.025)
    registry = TrialRegistry(tmp_path / "trials.json")
    return walk_forward(
        df, SmaCrossoverStrategy, GRID, registry=registry, **kwargs
    ), df, registry


def test_headline_is_oos_and_split_is_disjoint(tmp_path):
    wf, df, _ = _wf(tmp_path)
    n_is = int(len(df) * wf.is_fraction)
    # OOS report covers only bars AFTER the IS segment.
    assert wf.oos_result.provenance["start"] == str(df.index[n_is])
    assert wf.oos_result.provenance["end"] == str(df.index[-1])
    assert wf.is_result.provenance["end"] == str(df.index[n_is - 1])
    # No overlap.
    assert pd.Timestamp(wf.is_range[1]) < pd.Timestamp(wf.oos_range[0])


def test_best_params_come_from_grid(tmp_path):
    wf, _, _ = _wf(tmp_path)
    assert wf.best_params["fast"] in GRID["fast"]
    assert wf.best_params["slow"] in GRID["slow"]


def test_trials_counted_and_cumulative_across_runs(tmp_path):
    wf1, df, registry = _wf(tmp_path)
    assert wf1.n_trials_this_run == 4
    assert wf1.n_trials_cumulative == 4
    # Second run on same strategy/symbol/timeframe accumulates — history
    # of past trials is never forgotten.
    wf2 = walk_forward(df, SmaCrossoverStrategy, GRID, registry=registry)
    assert wf2.n_trials_cumulative == 8


def test_corrupt_trial_registry_refuses_silent_reset(tmp_path):
    path = tmp_path / "trials.json"
    path.write_text("{not json")
    with pytest.raises(RuntimeError, match="corrupt"):
        TrialRegistry(path).count("sma", "X", "1d")


def test_overfit_flag_fires_on_divergence(tmp_path):
    """With threshold just below 1.0, any OOS Sharpe below IS Sharpe flags.
    We search seeds for a run with positive IS Sharpe and worse OOS — the
    normal case for a tuned strategy on noise."""
    for seed in range(40):
        df = make_ohlcv(n=700, seed=seed, vol=0.025)
        registry = TrialRegistry(tmp_path / f"t{seed}.json")
        wf = walk_forward(
            df, SmaCrossoverStrategy, GRID, registry=registry,
            divergence_threshold=0.999,
        )
        is_s = wf.is_result.net.sharpe
        oos_s = wf.oos_result.net.sharpe
        if is_s is not None and is_s > 0 and (oos_s is None or oos_s < 0.999 * is_s):
            assert wf.overfit_flag is True
            assert any("OVERFIT" in v.upper() for v in wf.verdict)
            return
    pytest.fail("No seed produced the IS>0, OOS-worse configuration")


def test_overfit_rule_matches_definition(tmp_path):
    """The flag must equal the documented rule exactly, computed from the
    run's own IS/OOS Sharpes (default threshold 0.5)."""
    wf, _, _ = _wf(tmp_path)
    is_s = wf.is_result.net.sharpe
    oos_s = wf.oos_result.net.sharpe
    expected = bool(
        is_s is not None and is_s > 0 and (oos_s is None or oos_s < 0.5 * is_s)
    )
    assert wf.overfit_flag == expected


def test_refuses_tiny_split(tmp_path):
    df = make_ohlcv(n=15)
    with pytest.raises(ValueError, match="too little data"):
        walk_forward(
            df, SmaCrossoverStrategy, GRID,
            registry=TrialRegistry(tmp_path / "t.json"),
        )


# --- Deflated Sharpe ----------------------------------------------------------

def test_expected_max_sharpe_zero_for_single_trial():
    assert expected_max_sharpe(1, 0.02) == 0.0


def test_expected_max_sharpe_grows_with_trials():
    v = 0.01
    values = [expected_max_sharpe(n, v) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)
    assert values[-1] > values[0] > 0


def test_psr_hand_computed_normal_case():
    """Zero skew, kurt=3: PSR = Phi((SR-b)*sqrt(T-1)/sqrt(1 + SR²/2))."""
    from statistics import NormalDist

    sr, b, t = 0.1, 0.05, 101
    denom = math.sqrt(1.0 + ((3.0 - 1.0) / 4.0) * sr**2)
    expected = NormalDist().cdf((sr - b) * math.sqrt(t - 1) / denom)
    assert probabilistic_sharpe(sr, b, t) == pytest.approx(expected, rel=1e-12)


def test_dsr_decreases_as_trials_increase():
    rng = np.random.default_rng(9)
    r = pd.Series(rng.normal(0.001, 0.01, 800))
    d1 = deflated_sharpe(r, 365, n_trials=1)
    d100 = deflated_sharpe(r, 365, n_trials=100)
    d5000 = deflated_sharpe(r, 365, n_trials=5000)
    assert d1.dsr_probability > d100.dsr_probability > d5000.dsr_probability


def test_dsr_none_when_sharpe_not_computable():
    assert deflated_sharpe(pd.Series([0.0, 0.0, 0.0]), 365, 10) is None


def test_dsr_surfaces_raw_and_deflated_and_n(tmp_path):
    """The report must show raw Sharpe, the deflation, and the N it used."""
    wf, _, _ = _wf(tmp_path)
    if wf.deflated is not None:
        assert wf.deflated.n_trials == wf.n_trials_cumulative
        text = " ".join(wf.verdict)
        assert "raw Sharpe" in text and "trials" in text
