"""JSON-safe payload builders.

The frontend NEVER recomputes: every series it plots (equity gross/net,
drawdown) and every number it shows is produced here, so the dashboard and
the CLI report can never diverge.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Any

import pandas as pd

from .backtest import BacktestResult
from .metrics import Metrics
from .montecarlo import MonteCarloResult
from .walkforward import WalkForwardResult


def _clean(v: Any) -> Any:
    """JSON-safe scalar: NaN/inf become None/strings, never fake numbers."""
    if isinstance(v, float):
        if math.isnan(v):
            return None
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
    return v


def metrics_payload(m: Metrics) -> dict[str, Any]:
    d = {k: _clean(v) for k, v in asdict(m).items() if k != "extras"}
    d["low_sample"] = m.low_sample
    d["sample_size_verdict"] = m.sample_size_verdict()
    d["sum_trade_gross"] = _clean(m.extras.get("sum_trade_gross"))
    d["sum_trade_net"] = _clean(m.extras.get("sum_trade_net"))
    return d


def series_payload(s: pd.Series) -> list[list[Any]]:
    return [[ts.isoformat(), _clean(float(v))] for ts, v in s.items()]


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1.0


def trades_payload(trades: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    for row in trades.itertuples(index=False):
        d = row._asdict()
        d["entry_time"] = d["entry_time"].isoformat()
        d["exit_time"] = (
            d["exit_time"].isoformat() if pd.notna(d["exit_time"]) else None
        )
        out.append({k: _clean(v) for k, v in d.items()})
    return out


def backtest_payload(r: BacktestResult) -> dict[str, Any]:
    fees_pct_of_gross = None
    gross_sum = r.net.extras.get("sum_trade_gross")
    if gross_sum and gross_sum > 0:
        fees_pct_of_gross = (r.net.total_fees + r.net.total_slippage) / gross_sum
    return {
        "provenance": r.provenance,
        "strategy": r.strategy,
        "execution_rule": r.execution_rule,
        "cost_model": r.cost_model,
        "risk_free_rate": r.risk_free_rate,
        "init_cash": r.init_cash,
        "net": metrics_payload(r.net),
        "gross": metrics_payload(r.gross),
        "trades": trades_payload(r.trades),
        "equity_net": series_payload(r.equity_net),
        "equity_gross": series_payload(r.equity_gross),
        "drawdown_net": series_payload(drawdown_series(r.equity_net)),
        "cost_drag_fraction_of_gross": _clean(fees_pct_of_gross),
        "verdict": r.verdict,
        "disclaimer": r.disclaimer,
    }


def walkforward_payload(wf: WalkForwardResult) -> dict[str, Any]:
    return {
        "best_params": wf.best_params,
        "is_fraction": wf.is_fraction,
        "is_range": list(wf.is_range),
        "oos_range": list(wf.oos_range),
        "n_trials_this_run": wf.n_trials_this_run,
        "n_trials_cumulative": wf.n_trials_cumulative,
        "divergence_threshold": wf.divergence_threshold,
        "overfit_flag": wf.overfit_flag,
        "deflated": (
            {k: _clean(v) for k, v in asdict(wf.deflated).items()}
            | {
                "significant": wf.deflated.significant,
                "description": wf.deflated.describe(),
            }
            if wf.deflated is not None
            else None
        ),
        "verdict": wf.verdict,
        # OOS is the headline; IS is labelled optimistic wherever displayed.
        "oos": backtest_payload(wf.oos_result),
        "is_": backtest_payload(wf.is_result),
        "headline": "oos",
    }


def montecarlo_payload(mc: MonteCarloResult) -> dict[str, Any]:
    d = {k: _clean(v) for k, v in asdict(mc).items()}
    d["description"] = mc.describe()
    return d
