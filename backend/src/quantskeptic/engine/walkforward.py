"""Walk-forward / out-of-sample evaluation — the overfitting defense.

A backtest of a tuned strategy on the data it was tuned on is the single
most common way this kind of tool lies. Here:

- History is split into IN-SAMPLE (IS, default first 70%) and
  OUT-OF-SAMPLE (OOS, the rest). Parameters are chosen on IS only; the
  HEADLINE metrics come from OOS only.
- IS and OOS Sharpe are shown side by side. If OOS Sharpe falls below a
  configurable fraction of IS Sharpe (default 50%), the verdict flags
  "likely overfit — edge does not survive out of sample".
- Every parameter configuration evaluated is counted — cumulatively, across
  sessions, via :class:`TrialRegistry` — and a deflated Sharpe (Bailey &
  López de Prado) is reported next to the raw one.

This is a single anchored IS/OOS split; rolling multi-fold walk-forward is
a planned refinement (it only makes the verdict stricter).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import pandas as pd

from .. import config
from ..strategies.base import Strategy
from .backtest import BacktestResult, run_backtest
from .costs import CostModel
from .deflated_sharpe import DeflatedSharpe, deflated_sharpe
from .trials import TrialRegistry

DEFAULT_IS_FRACTION = 0.7
DEFAULT_DIVERGENCE_THRESHOLD = 0.5


@dataclass
class WalkForwardResult:
    """IS selection + OOS verdict for one strategy/symbol/timeframe."""

    best_params: dict[str, Any]
    is_result: BacktestResult
    oos_result: BacktestResult  # THE HEADLINE
    is_fraction: float
    is_range: tuple[str, str]
    oos_range: tuple[str, str]
    n_trials_this_run: int
    n_trials_cumulative: int
    divergence_threshold: float
    overfit_flag: bool
    deflated: DeflatedSharpe | None
    verdict: list[str] = field(default_factory=list)


def _slice_with_attrs(df: pd.DataFrame, sl: slice) -> pd.DataFrame:
    out = df.iloc[sl].copy()
    out.attrs.update(df.attrs)
    return out


def _param_grid(grid: dict[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*grid.values())]


def _net_sharpe(result: BacktestResult) -> float | None:
    return result.net.sharpe


def walk_forward(
    df: pd.DataFrame,
    strategy_cls: type[Strategy],
    param_grid: dict[str, Sequence[Any]],
    costs: CostModel | None = None,
    is_fraction: float = DEFAULT_IS_FRACTION,
    divergence_threshold: float = DEFAULT_DIVERGENCE_THRESHOLD,
    registry: TrialRegistry | None = None,
    init_cash: float = config.DEFAULT_INIT_CASH,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    min_trades: int = config.MIN_TRADES_FOR_CONFIDENCE,
) -> WalkForwardResult:
    """Select params on IS, report on OOS, count trials, deflate the Sharpe."""
    if not 0.1 <= is_fraction <= 0.9:
        raise ValueError("is_fraction must be within [0.1, 0.9]")
    combos = _param_grid(param_grid)
    if not combos:
        raise ValueError("param_grid produced no combinations")

    n_is = int(len(df) * is_fraction)
    if n_is < 10 or len(df) - n_is < 10:
        raise ValueError(
            f"Split leaves too little data (IS {n_is}, OOS {len(df) - n_is} "
            "bars). Refusing to produce numbers with no power."
        )
    is_df = _slice_with_attrs(df, slice(0, n_is))
    oos_df = _slice_with_attrs(df, slice(n_is, len(df)))

    costs = costs if costs is not None else CostModel()
    registry = registry if registry is not None else TrialRegistry()
    if "periods_per_year" not in df.attrs or "timeframe" not in df.attrs:
        from ..errors import DataIntegrityError

        raise DataIntegrityError(
            "Data lacks provenance attrs (periods_per_year/timeframe); use "
            "the data layer. The engine will not guess."
        )
    ppy = float(df.attrs["periods_per_year"])

    # --- Selection on IS ONLY -----------------------------------------------
    # Causality is verified once on the first combo (same code path for all
    # combos of a strategy class); the final OOS run re-verifies.
    best: tuple[float, dict[str, Any], BacktestResult] | None = None
    trial_sharpes_pp: list[float] = []
    for i, params in enumerate(combos):
        strat = strategy_cls(**params)
        result = run_backtest(
            is_df, strat, costs=costs, init_cash=init_cash,
            risk_free_rate=risk_free_rate, min_trades=min_trades,
            verify_causality=(i == 0),
        )
        s = _net_sharpe(result)
        trial_sharpes_pp.append(0.0 if s is None else s / math.sqrt(ppy))
        score = -math.inf if s is None else s
        if best is None or score > best[0]:
            best = (score, params, result)
    assert best is not None
    _, best_params, is_result = best

    # --- Trial accounting (cumulative, persisted) ----------------------------
    strategy_name = strategy_cls.name
    symbol = str(df.attrs.get("symbol", "UNKNOWN"))
    timeframe = str(df.attrs["timeframe"])
    n_cumulative = registry.record(strategy_name, symbol, timeframe, len(combos))

    # --- The headline: chosen params on unseen OOS data ----------------------
    oos_result = run_backtest(
        oos_df, strategy_cls(**best_params), costs=costs, init_cash=init_cash,
        risk_free_rate=risk_free_rate, min_trades=min_trades,
        verify_causality=True,
    )

    # --- Overfit flag ---------------------------------------------------------
    is_sharpe = _net_sharpe(is_result)
    oos_sharpe = _net_sharpe(oos_result)
    overfit = False
    if is_sharpe is not None and is_sharpe > 0:
        overfit = oos_sharpe is None or oos_sharpe < divergence_threshold * is_sharpe

    # --- Deflated Sharpe on the OOS return stream ----------------------------
    oos_returns = oos_result.equity_net.pct_change().dropna()
    deflated = deflated_sharpe(
        oos_returns, ppy, n_trials=max(n_cumulative, 1),
        trial_sharpes_per_period=trial_sharpes_pp,
    )

    verdict: list[str] = [oos_result.net.sample_size_verdict()]
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    verdict.append(
        f"IS Sharpe {fmt(is_sharpe)} vs OOS Sharpe {fmt(oos_sharpe)} "
        f"(divergence threshold {divergence_threshold:.0%})."
    )
    if overfit:
        verdict.append(
            "⚠ LIKELY OVERFIT — edge does not survive out of sample. The "
            "OOS Sharpe fell below the configured fraction of IS Sharpe."
        )
    if deflated is not None:
        verdict.append(
            f"Deflated Sharpe (cumulative {n_cumulative} trials ever run on "
            f"{strategy_name}/{symbol}/{timeframe}): {deflated.describe()}"
        )
        if not deflated.significant:
            verdict.append(
                "⚠ NOT SIGNIFICANT after trial deflation — the raw Sharpe is "
                "explainable by having tried enough configurations."
            )
    else:
        verdict.append("Deflated Sharpe: n/a (OOS Sharpe not computable).")

    return WalkForwardResult(
        best_params=best_params,
        is_result=is_result,
        oos_result=oos_result,
        is_fraction=is_fraction,
        is_range=(str(is_df.index[0]), str(is_df.index[-1])),
        oos_range=(str(oos_df.index[0]), str(oos_df.index[-1])),
        n_trials_this_run=len(combos),
        n_trials_cumulative=n_cumulative,
        divergence_threshold=divergence_threshold,
        overfit_flag=overfit,
        deflated=deflated,
        verdict=verdict,
    )
