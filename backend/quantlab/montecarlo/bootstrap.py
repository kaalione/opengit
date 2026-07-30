"""Monte Carlo via resampling — sequence-preserving by default.

The naive Monte Carlo (shuffle realized trades i.i.d.) makes risk look milder
than reality: real drawdowns come from losing STREAKS, and shuffling individual
trades independently destroys those streaks and understates worst-case drawdown.

So the DEFAULT here is a **stationary block bootstrap** (Politis & Romano) that
resamples contiguous BLOCKS of bars — preserving short-run dependence and loss
clustering — and re-runs the strategy on each resampled path. The i.i.d.
trade-shuffle is still available but is explicitly labelled OPTIMISTIC.

Every run seeds the RNG and records the seed, so any reported distribution is
reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantlab.config import CostConfig
from quantlab.engine.backtest import run_backtest
from quantlab.metrics.core import max_drawdown

_PERCENTILES = [5, 25, 50, 75, 95]


@dataclass
class MonteCarloResult:
    method: str                       # "block_bootstrap" or "iid_trade_shuffle"
    optimistic_warning: str | None    # non-None for the i.i.d. method
    n_runs: int
    seed: int
    mean_block: float | None          # None for the trade-shuffle method
    prob_of_loss: float
    return_percentiles: dict          # {5: .., 25: .., 50: .., 75: .., 95: ..}
    worst_case_drawdown: float        # most negative drawdown across runs
    median_drawdown: float
    total_returns: np.ndarray = field(repr=False, default=None)
    drawdowns: np.ndarray = field(repr=False, default=None)


def stationary_block_indices(
    pool: np.ndarray, length: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Stationary bootstrap index sequence of ``length`` drawn from ``pool``.

    Blocks have geometric length with mean ``mean_block``; between blocks a new
    random start is chosen, otherwise we advance by one (wrapping). This
    preserves contiguous runs — the whole point.
    """
    m = len(pool)
    p = 1.0 / mean_block
    out = np.empty(length, dtype=np.int64)
    idx = int(rng.integers(0, m))
    for t in range(length):
        out[t] = pool[idx]
        if rng.random() < p:
            idx = int(rng.integers(0, m))
        else:
            idx = (idx + 1) % m
    return out


def _bar_shapes(df: pd.DataFrame):
    """Decompose each bar (from index 1 on) into scale-free ratios that can be
    chained into any order to form a valid OHLCV path."""
    o = df["open"].to_numpy()
    h = df["high"].to_numpy()
    low = df["low"].to_numpy()
    c = df["close"].to_numpy()
    v = df["volume"].to_numpy()
    prev_c = c[:-1]
    gap = o[1:] / prev_c        # overnight gap open_i / close_{i-1}
    ro = c[1:] / o[1:]          # close/open
    rh = h[1:] / o[1:]          # high/open
    rl = low[1:] / o[1:]        # low/open
    vol = v[1:]
    return gap, ro, rh, rl, vol


def _reconstruct_ohlcv(df, order, shapes, start_close) -> pd.DataFrame:
    """Chain the resampled bar shapes into a valid OHLCV path (vectorized).

    close[k] = start_close * prod(gap*ro up to k); open[k] = close[k] / ro[k];
    high/low scale off open. No python loop over bars.
    """
    gap, ro, rh, rl, vol = shapes
    g = gap[order]; r_o = ro[order]; r_h = rh[order]; r_l = rl[order]; vv = vol[order]
    close = start_close * np.cumprod(g * r_o)
    open_ = close / r_o
    high = open_ * r_h
    low = open_ * r_l
    idx = df.index[1:1 + len(order)]
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vv}, index=idx)


def run_monte_carlo_block(
    df: pd.DataFrame,
    strategy,
    *,
    symbol: str,
    timeframe: str,
    periods_per_year: float,
    cost: CostConfig | None = None,
    n_runs: int = 10_000,
    mean_block: float = 10.0,
    seed: int = 12345,
    init_cash: float = 10_000.0,
) -> MonteCarloResult:
    """Block-bootstrap the bar series and re-run the strategy on each path."""
    cost = cost or CostConfig()
    rng = np.random.default_rng(seed)
    shapes = _bar_shapes(df)
    n_bars = len(shapes[0])
    if n_bars < 5:
        raise ValueError("not enough bars for a block bootstrap")
    pool = np.arange(n_bars)
    start_close = float(df["close"].iloc[0])

    total_returns = np.empty(n_runs)
    drawdowns = np.empty(n_runs)
    for i in range(n_runs):
        order = stationary_block_indices(pool, n_bars, mean_block, rng)
        sim_df = _reconstruct_ohlcv(df, order, shapes, start_close)
        res = run_backtest(
            sim_df, strategy, symbol=symbol, timeframe=timeframe,
            periods_per_year=periods_per_year, cost=cost, init_cash=init_cash,
        )
        eq = res.portfolio.value()
        total_returns[i] = float(eq.iloc[-1] / eq.iloc[0] - 1.0)
        drawdowns[i] = max_drawdown(eq)

    return _summarize("block_bootstrap", None, n_runs, seed, mean_block, total_returns, drawdowns)


def run_monte_carlo_iid_trades(
    result,
    *,
    n_runs: int = 10_000,
    seed: int = 12345,
    init_cash: float = 10_000.0,
) -> MonteCarloResult:
    """I.I.D. resample of realized per-trade returns.

    OPTIMISTIC ON DRAWDOWN: shuffling trades independently destroys losing-streak
    structure, so worst-case drawdown here is milder than reality. Provided for
    comparison only — the block bootstrap is the honest default.
    """
    trades = result.trades
    if len(trades) < 2:
        raise ValueError("need at least 2 closed trades for a trade-shuffle bootstrap")
    notional = trades["size"] * trades["entry_price"]
    trade_returns = (trades["net_pnl"] / notional).to_numpy()
    rng = np.random.default_rng(seed)
    k = len(trade_returns)

    total_returns = np.empty(n_runs)
    drawdowns = np.empty(n_runs)
    for i in range(n_runs):
        sample = trade_returns[rng.integers(0, k, size=k)]
        equity = init_cash * np.cumprod(1.0 + sample)
        equity = np.concatenate([[init_cash], equity])
        total_returns[i] = equity[-1] / equity[0] - 1.0
        drawdowns[i] = max_drawdown(pd.Series(equity))

    return _summarize(
        "iid_trade_shuffle",
        "OPTIMISTIC on drawdown — destroys streak structure. Not the honest default.",
        n_runs, seed, None, total_returns, drawdowns,
    )


def _summarize(method, warning, n_runs, seed, mean_block, total_returns, drawdowns) -> MonteCarloResult:
    pct = {q: float(np.percentile(total_returns, q)) for q in _PERCENTILES}
    return MonteCarloResult(
        method=method,
        optimistic_warning=warning,
        n_runs=int(n_runs),
        seed=int(seed),
        mean_block=mean_block,
        prob_of_loss=float(np.mean(total_returns < 0.0)),
        return_percentiles=pct,
        worst_case_drawdown=float(np.min(drawdowns)),
        median_drawdown=float(np.median(drawdowns)),
        total_returns=total_returns,
        drawdowns=drawdowns,
    )
