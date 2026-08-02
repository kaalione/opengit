"""Monte Carlo resampling — sequence-preserving by default.

Real drawdowns come from LOSING STREAKS. Shuffling individual observations
i.i.d. destroys streak structure and makes worst-case drawdown look milder
than reality. Therefore:

- DEFAULT: stationary block bootstrap (Politis & Romano) over the
  strategy's realized PER-BAR net return series. Blocks of random
  (geometric) length preserve loss clustering.
- The i.i.d. per-trade shuffle is still available but is always labelled
  "OPTIMISTIC on drawdown — destroys streak structure".
- The RNG is seeded and the seed is logged on every report: same seed,
  same numbers, reproducible skepticism.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_N_RUNS = 10_000
DEFAULT_SEED = 42
PERCENTILES = (5, 25, 50, 75, 95)


@dataclass(frozen=True)
class MonteCarloResult:
    """Distribution of outcomes across resampled paths."""

    method: str
    method_caveat: str
    n_runs: int
    n_periods: int
    seed: int
    mean_block_len: float | None
    prob_loss: float  # P(total return < 0)
    return_percentiles: dict[int, float]  # {5: ..., 25: ..., ...}
    drawdown_percentiles: dict[int, float]  # of each path's MAX drawdown
    worst_drawdown: float  # single worst path

    def describe(self) -> list[str]:
        rp, dp = self.return_percentiles, self.drawdown_percentiles
        return [
            f"Monte Carlo: {self.method}, {self.n_runs:,} runs, seed={self.seed} "
            "(logged for reproducibility).",
            self.method_caveat,
            f"P(loss): {self.prob_loss:.1%}",
            "Total return percentiles: "
            + ", ".join(f"p{p}={rp[p]:+.1%}" for p in PERCENTILES),
            "Max-drawdown percentiles: "
            + ", ".join(f"p{p}={dp[p]:.1%}" for p in PERCENTILES),
            f"Worst-case drawdown across all runs: {self.worst_drawdown:.1%}",
        ]


def _stationary_bootstrap_indices(
    n: int, n_runs: int, mean_block_len: float, rng: np.random.Generator
) -> np.ndarray:
    """(n_runs, n) index matrix via the stationary bootstrap.

    Each step continues the current block with prob 1-p or jumps to a random
    new start with prob p, where p = 1/mean_block_len. Geometric block
    lengths preserve serial structure on average length ``mean_block_len``.
    """
    p = 1.0 / mean_block_len
    idx = np.empty((n_runs, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_runs)
    restarts = rng.random((n_runs, n)) < p
    new_starts = rng.integers(0, n, size=(n_runs, n))
    for t in range(1, n):
        cont = (idx[:, t - 1] + 1) % n  # wrap: circular bootstrap
        idx[:, t] = np.where(restarts[:, t], new_starts[:, t], cont)
    return idx


def _paths_stats(paths_returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(total_return, max_drawdown) per path; drawdowns are negative."""
    equity = np.cumprod(1.0 + paths_returns, axis=1)
    total_return = equity[:, -1] - 1.0
    peaks = np.maximum.accumulate(equity, axis=1)
    dd = equity / peaks - 1.0
    return total_return, dd.min(axis=1)


def block_bootstrap(
    bar_returns: pd.Series,
    n_runs: int = DEFAULT_N_RUNS,
    seed: int = DEFAULT_SEED,
    mean_block_len: float | None = None,
    chunk: int = 2_000,
) -> MonteCarloResult:
    """DEFAULT method: stationary block bootstrap of realized bar returns."""
    r = bar_returns.dropna().to_numpy(dtype=np.float64)
    n = len(r)
    if n < 30:
        raise ValueError(
            f"Only {n} bar returns — too few to resample meaningfully. "
            "Refusing to produce a distribution with no power."
        )
    if mean_block_len is None:
        mean_block_len = max(5.0, round(n ** (1 / 3)))  # standard n^(1/3) scale
    rng = np.random.default_rng(seed)
    totals = np.empty(n_runs)
    maxdds = np.empty(n_runs)
    done = 0
    while done < n_runs:
        m = min(chunk, n_runs - done)
        idx = _stationary_bootstrap_indices(n, m, mean_block_len, rng)
        t, d = _paths_stats(r[idx])
        totals[done : done + m] = t
        maxdds[done : done + m] = d
        done += m
    return MonteCarloResult(
        method="stationary block bootstrap of bar returns",
        method_caveat=(
            "Sequence-preserving: blocks keep loss streaks intact, so "
            "drawdown estimates stay honest."
        ),
        n_runs=n_runs,
        n_periods=n,
        seed=seed,
        mean_block_len=float(mean_block_len),
        prob_loss=float((totals < 0).mean()),
        return_percentiles={p: float(np.percentile(totals, p)) for p in PERCENTILES},
        drawdown_percentiles={p: float(np.percentile(maxdds, p)) for p in PERCENTILES},
        worst_drawdown=float(maxdds.min()),
    )


def iid_trade_shuffle(
    trade_returns: pd.Series,
    n_runs: int = DEFAULT_N_RUNS,
    seed: int = DEFAULT_SEED,
) -> MonteCarloResult:
    """OPTIMISTIC alternative: i.i.d. resampling of per-trade returns.

    Explicitly labelled: destroying streak structure understates worst-case
    drawdown. Available for comparison, never the default.
    """
    r = trade_returns.dropna().to_numpy(dtype=np.float64)
    n = len(r)
    if n < 10:
        raise ValueError(
            f"Only {n} trade returns — too few to shuffle meaningfully."
        )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_runs, n))
    totals, maxdds = _paths_stats(r[idx])
    return MonteCarloResult(
        method="i.i.d. trade shuffle",
        method_caveat=(
            "⚠ OPTIMISTIC ON DRAWDOWN — i.i.d. shuffling destroys streak "
            "structure; real losing streaks cluster harder than this shows."
        ),
        n_runs=n_runs,
        n_periods=n,
        seed=seed,
        mean_block_len=None,
        prob_loss=float((totals < 0).mean()),
        return_percentiles={p: float(np.percentile(totals, p)) for p in PERCENTILES},
        drawdown_percentiles={p: float(np.percentile(maxdds, p)) for p in PERCENTILES},
        worst_drawdown=float(maxdds.min()),
    )
