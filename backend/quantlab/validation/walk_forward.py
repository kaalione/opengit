"""Walk-forward / out-of-sample validation.

History is split chronologically into in-sample (IS) and out-of-sample (OOS).
Parameters are chosen on IS ONLY; the headline metrics come from OOS. Reporting
an IS-only result requires an explicit flag and is labelled OPTIMISTIC.

Two independent overfitting lenses come out of this:

* **Empirical hold-out** — IS vs OOS Sharpe side by side. If OOS Sharpe falls
  below ``divergence_threshold`` × IS Sharpe (default 50%), the edge did not
  survive out of sample.
* **Statistical (deflated Sharpe)** — every configuration tried on IS is a
  trial; the more you try, the higher a Sharpe you expect by luck. The deflated
  Sharpe corrects the selected IS Sharpe for that trial count.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import pandas as pd

from quantlab.config import CostConfig, ReportConfig
from quantlab.engine.backtest import run_backtest
from quantlab.metrics.core import Metrics, compute_metrics_for_window
from quantlab.validation.deflated_sharpe import (
    DeflatedSharpeResult,
    deflated_sharpe_ratio,
    per_period_sharpe,
)
from quantlab.validation.trials import TrialRegistry

#: Sensible default grids for the shipped strategies.
DEFAULT_GRIDS: dict[str, dict[str, list]] = {
    "sma": {"fast": [10, 20, 30, 50], "slow": [50, 100, 150, 200]},
    "rsi": {"window": [7, 14, 21], "oversold": [20, 25, 30], "exit_level": [50, 60]},
    "momentum": {"lookback": [30, 60, 90, 120], "threshold": [0.0, 0.02, 0.05]},
}


@dataclass
class WalkForwardResult:
    symbol: str
    timeframe: str
    strategy_name: str
    best_params: dict
    oos_start: pd.Timestamp

    is_metrics: Metrics
    oos_metrics: Metrics          # the HEADLINE (unless in_sample_only)
    in_sample_only: bool
    headline_is_optimistic: bool  # True iff reporting IS-only

    n_configs_this_run: int
    divergence_threshold: float
    deflated: DeflatedSharpeResult

    full_result: object = field(repr=False, default=None)

    @property
    def is_sharpe_pp(self) -> float:
        return per_period_sharpe(_returns_window(self.full_result, None, self.oos_start))

    @property
    def oos_sharpe_pp(self) -> float:
        return per_period_sharpe(_returns_window(self.full_result, self.oos_start, None))

    @property
    def divergence_ratio(self) -> float:
        """OOS / IS per-period Sharpe. NaN if IS Sharpe is non-positive."""
        is_s = self.is_sharpe_pp
        if not (is_s > 0):
            return float("nan")
        return self.oos_sharpe_pp / is_s

    @property
    def likely_overfit_by_oos(self) -> bool:
        """True if the OOS edge collapsed relative to IS (or IS had an edge and
        OOS lost money)."""
        is_s = self.is_sharpe_pp
        if is_s > 0:
            ratio = self.divergence_ratio
            return ratio != ratio or ratio < self.divergence_threshold  # NaN or below
        return False


def _returns_window(result, start, end):
    r = pd.Series(result.returns)
    if start is not None:
        r = r[r.index >= start]
    if end is not None:
        r = r[r.index < end]
    return r


def _expand_grid(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def run_walk_forward(
    df: pd.DataFrame,
    strategy_cls,
    param_grid: dict[str, list],
    *,
    symbol: str,
    timeframe: str,
    periods_per_year: float,
    cost: CostConfig | None = None,
    report: ReportConfig | None = None,
    oos_fraction: float = 0.3,
    divergence_threshold: float = 0.5,
    in_sample_only: bool = False,
    trial_registry: TrialRegistry | None = None,
    init_cash: float = 10_000.0,
) -> WalkForwardResult:
    """Optimize on IS, evaluate on OOS. See module docstring."""
    if not (0.05 <= oos_fraction <= 0.95):
        raise ValueError("oos_fraction must be within [0.05, 0.95]")
    cost = cost or CostConfig()
    report = report or ReportConfig()

    n = len(df)
    split_idx = int(n * (1.0 - oos_fraction))
    if split_idx < 2 or split_idx >= n:
        raise ValueError("not enough data to form both IS and OOS segments")
    is_df = df.iloc[:split_idx]
    oos_start = df.index[split_idx]

    # --- optimize on IS ONLY (never touches OOS) ---------------------------
    configs = _expand_grid(param_grid)
    best = None
    best_sharpe = float("-inf")
    trial_sharpes: list[float] = []

    for params in configs:
        try:
            strat = strategy_cls(**params)
        except (ValueError, TypeError):
            continue  # invalid combo (e.g. SMA fast >= slow)
        res_is = run_backtest(
            is_df, strat, symbol=symbol, timeframe=timeframe,
            periods_per_year=periods_per_year, cost=cost, init_cash=init_cash,
        )
        s = per_period_sharpe(res_is.returns)
        trial_sharpes.append(s)
        # Prefer configs with a real track record; treat NaN as worst.
        score = s if s == s else float("-inf")
        if score > best_sharpe:
            best_sharpe = score
            best = params

    if best is None:
        raise ValueError("no valid parameter configuration in the grid")

    best_strat = strategy_cls(**best)

    # Persist this run's trials for the cumulative (cross-run) deflation.
    if trial_registry is not None:
        trial_registry.record(best_strat.name, symbol, timeframe, trial_sharpes)

    # --- final run on FULL data, slice into IS / OOS -----------------------
    full = run_backtest(
        df, best_strat, symbol=symbol, timeframe=timeframe,
        periods_per_year=periods_per_year, cost=cost, init_cash=init_cash,
    )
    is_metrics = compute_metrics_for_window(full, df.index[0], oos_start, report)
    oos_metrics = compute_metrics_for_window(full, oos_start, df.index[-1] + _one_step(df), report)

    # --- deflated Sharpe on the SELECTED config's IS returns ---------------
    cumulative_sharpes = trial_sharpes
    if trial_registry is not None:
        cumulative_sharpes = trial_registry.sharpes(best_strat.name, symbol, timeframe) or trial_sharpes
    deflated = deflated_sharpe_ratio(
        _returns_window(full, None, oos_start),
        periods_per_year=periods_per_year,
        n_trials=len(cumulative_sharpes),
        trial_sharpes=cumulative_sharpes,
    )

    return WalkForwardResult(
        symbol=symbol,
        timeframe=timeframe,
        strategy_name=best_strat.name,
        best_params=best,
        oos_start=oos_start,
        is_metrics=is_metrics,
        oos_metrics=oos_metrics,
        in_sample_only=in_sample_only,
        headline_is_optimistic=in_sample_only,
        n_configs_this_run=len(trial_sharpes),
        divergence_threshold=divergence_threshold,
        deflated=deflated,
        full_result=full,
    )


def _one_step(df: pd.DataFrame) -> pd.Timedelta:
    if len(df.index) >= 2:
        return df.index[-1] - df.index[-2]
    return pd.Timedelta(0)


