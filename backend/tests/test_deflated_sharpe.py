"""Deflated / Probabilistic Sharpe (Bailey & Lopez de Prado)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantlab.validation.deflated_sharpe import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    per_period_sharpe,
    probabilistic_sharpe_ratio,
)


def _returns(mean, n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mean, 0.02, n))


def test_psr_decreases_as_benchmark_rises():
    r = _returns(0.002)
    assert probabilistic_sharpe_ratio(r, 0.0) > probabilistic_sharpe_ratio(r, 0.1)


def test_psr_is_a_probability():
    r = _returns(0.001)
    p = probabilistic_sharpe_ratio(r, 0.0)
    assert 0.0 <= p <= 1.0


def test_expected_max_sharpe_grows_with_trials():
    v = 0.01
    assert expected_max_sharpe(2, v) < expected_max_sharpe(10, v) < expected_max_sharpe(1000, v)


def test_expected_max_sharpe_zero_without_selection():
    assert expected_max_sharpe(1, 0.05) == 0.0   # a single trial: no selection bias
    assert expected_max_sharpe(100, 0.0) == 0.0   # no variance across trials


def test_more_trials_lowers_the_deflated_sharpe():
    r = _returns(0.0025, n=750)
    trials_few = [0.02, 0.05, 0.03]
    trials_many = [0.02, 0.05, 0.03] * 40  # same variance, far more trials
    dsr_few = deflated_sharpe_ratio(r, periods_per_year=365, n_trials=len(trials_few), trial_sharpes=trials_few)
    dsr_many = deflated_sharpe_ratio(r, periods_per_year=365, n_trials=len(trials_many), trial_sharpes=trials_many)
    assert dsr_many.expected_max_sharpe > dsr_few.expected_max_sharpe
    assert dsr_many.deflated_sharpe < dsr_few.deflated_sharpe


def test_annualized_sharpe_is_per_period_times_sqrt_ppy():
    r = _returns(0.001)
    res = deflated_sharpe_ratio(r, periods_per_year=365, n_trials=1, trial_sharpes=None)
    assert res.raw_sharpe_annualized == pytest.approx(res.raw_sharpe_per_period * math.sqrt(365))


def test_strong_edge_beats_weak_edge_on_dsr():
    strong = _returns(0.004, seed=1)
    weak = _returns(0.0005, seed=1)
    trials = [0.02, 0.04, 0.01, 0.03]
    d_strong = deflated_sharpe_ratio(strong, periods_per_year=365, n_trials=4, trial_sharpes=trials)
    d_weak = deflated_sharpe_ratio(weak, periods_per_year=365, n_trials=4, trial_sharpes=trials)
    assert d_strong.deflated_sharpe > d_weak.deflated_sharpe
