"""Monte Carlo honesty: reproducible seeds, streak preservation, labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantskeptic.engine.montecarlo import (
    PERCENTILES,
    block_bootstrap,
    iid_trade_shuffle,
)


def _streaky_returns(n=500, seed=3) -> pd.Series:
    """Autocorrelated returns with pronounced losing streaks (regimes)."""
    rng = np.random.default_rng(seed)
    out = []
    state = 1
    for _ in range(n):
        if rng.random() < 0.05:
            state = -state
        mu = 0.004 if state > 0 else -0.006
        out.append(rng.normal(mu, 0.01))
    return pd.Series(out)


def test_same_seed_same_numbers():
    r = _streaky_returns()
    a = block_bootstrap(r, n_runs=500, seed=7)
    b = block_bootstrap(r, n_runs=500, seed=7)
    assert a.return_percentiles == b.return_percentiles
    assert a.worst_drawdown == b.worst_drawdown


def test_different_seed_different_numbers():
    r = _streaky_returns()
    a = block_bootstrap(r, n_runs=500, seed=7)
    b = block_bootstrap(r, n_runs=500, seed=8)
    assert a.return_percentiles != b.return_percentiles


def test_seed_is_logged():
    r = _streaky_returns()
    mc = block_bootstrap(r, n_runs=200, seed=123)
    assert mc.seed == 123
    assert any("seed=123" in line for line in mc.describe())


def test_percentiles_ordered_and_complete():
    mc = block_bootstrap(_streaky_returns(), n_runs=1000, seed=1)
    rp = [mc.return_percentiles[p] for p in PERCENTILES]
    assert rp == sorted(rp)
    dp = [mc.drawdown_percentiles[p] for p in PERCENTILES]
    assert dp == sorted(dp)  # drawdowns negative: p5 most severe
    assert mc.worst_drawdown <= dp[0]


def test_prob_loss_zero_on_always_positive_returns():
    r = pd.Series(np.full(200, 0.002))
    mc = block_bootstrap(r, n_runs=300, seed=2)
    assert mc.prob_loss == 0.0


def test_block_bootstrap_shows_worse_drawdowns_than_iid_on_streaky_data():
    """THE reason block is the default: on streaky returns, i.i.d. shuffling
    destroys loss clustering and reports milder tail drawdowns."""
    r = _streaky_returns(n=600, seed=11)
    block = block_bootstrap(r, n_runs=2000, seed=5)
    iid = iid_trade_shuffle(r, n_runs=2000, seed=5)
    assert block.drawdown_percentiles[5] < iid.drawdown_percentiles[5]


def test_iid_method_is_labelled_optimistic():
    mc = iid_trade_shuffle(_streaky_returns(), n_runs=200, seed=4)
    assert "OPTIMISTIC" in mc.method_caveat
    assert "streak" in mc.method_caveat


def test_block_refuses_tiny_samples():
    with pytest.raises(ValueError, match="too few"):
        block_bootstrap(pd.Series([0.01] * 10), n_runs=100, seed=1)
