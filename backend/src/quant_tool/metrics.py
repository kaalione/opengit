"""Performance metrics computed from the net equity curve and trade log.

Honesty rules baked in:

* ``periods_per_year`` is a required argument — annualization is a property
  of the provider/timeframe (crypto 1d=365, stocks 1d=252), never a global
  constant hidden in here.
* The risk-free rate is an explicit field on the result and is printed on
  every report, even when it is 0%.
* Sample-size guard: below ``min_trades`` closed trades (default 30) the
  verdict leads with "N too small to trust" — a win rate or Sharpe from a
  handful of trades has no statistical power and must not look confident.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_MIN_TRADES = 30


@dataclass(frozen=True)
class MetricsReport:
    """A metric set plus the assumptions it was computed under."""

    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float                # negative fraction, e.g. -0.35
    avg_drawdown_recovery_days: float  # NaN if no completed recovery yet
    win_rate: float                    # NaN if no closed trades
    profit_factor: float               # inf if no losing trades
    exposure: float                    # fraction of bars with a position
    trade_count: int                   # CLOSED trades only
    open_trade_count: int
    total_fees: float
    total_slippage: float
    gross_pnl: float
    net_pnl: float
    # assumptions / guards
    periods_per_year: float
    risk_free_rate: float
    min_trades: int
    sample_too_small: bool

    @property
    def sample_verdict(self) -> str:
        if self.sample_too_small:
            return (
                f"N too small to trust — {self.trade_count} closed trades is below "
                f"the {self.min_trades}-trade threshold; these numbers have no "
                "statistical power. Do not act on them."
            )
        return f"Sample size OK ({self.trade_count} closed trades >= {self.min_trades})."


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    periods_per_year: float,
    risk_free_rate: float = 0.0,
    min_trades: int = DEFAULT_MIN_TRADES,
) -> MetricsReport:
    """Compute the metric set from a net equity curve and per-trade log.

    Args:
        equity: portfolio value per bar, net of all costs.
        trades: trade log with gross_pnl/fees/slippage_cost/net_pnl/status.
        periods_per_year: annualization factor from the data provider.
        risk_free_rate: ANNUAL risk-free rate used for Sharpe/Sortino excess
            returns; stated on every report.
        min_trades: sample-size guard threshold.
    """
    if len(equity) < 2:
        raise ValueError("Equity curve must have at least 2 points")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")

    returns = equity.pct_change().dropna()
    rf_per_period = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = returns - rf_per_period

    n_periods = len(equity) - 1
    end, start = float(equity.iloc[-1]), float(equity.iloc[0])
    cagr = (end / start) ** (periods_per_year / n_periods) - 1.0 if start > 0 and end > 0 else float("nan")

    std = float(excess.std(ddof=1))
    sharpe = float(excess.mean()) / std * math.sqrt(periods_per_year) if std > 0 else float("nan")

    downside = np.minimum(excess.to_numpy(), 0.0)
    dd_dev = float(np.sqrt(np.mean(downside**2)))
    sortino = float(excess.mean()) / dd_dev * math.sqrt(periods_per_year) if dd_dev > 0 else float("nan")

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = float(drawdown.min())
    avg_recovery = _avg_drawdown_recovery_days(equity, drawdown)

    closed = trades[trades["status"] == "closed"] if len(trades) else trades
    n_closed = int(len(closed))
    n_open = int(len(trades) - n_closed)
    if n_closed:
        wins = closed["net_pnl"] > 0
        win_rate = float(wins.mean())
        gross_wins = float(closed.loc[wins, "net_pnl"].sum())
        gross_losses = float(-closed.loc[~wins, "net_pnl"].sum())
        profit_factor = gross_wins / gross_losses if gross_losses > 0 else float("inf")
    else:
        win_rate = float("nan")
        profit_factor = float("nan")

    exposure = _exposure(equity.index, trades)

    return MetricsReport(
        cagr=cagr,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        avg_drawdown_recovery_days=avg_recovery,
        win_rate=win_rate,
        profit_factor=profit_factor,
        exposure=exposure,
        trade_count=n_closed,
        open_trade_count=n_open,
        total_fees=float(trades["fees"].sum()) if len(trades) else 0.0,
        total_slippage=float(trades["slippage_cost"].sum()) if len(trades) else 0.0,
        gross_pnl=float(trades["gross_pnl"].sum()) if len(trades) else 0.0,
        net_pnl=float(trades["net_pnl"].sum()) if len(trades) else 0.0,
        periods_per_year=float(periods_per_year),
        risk_free_rate=float(risk_free_rate),
        min_trades=int(min_trades),
        sample_too_small=n_closed < min_trades,
    )


def _avg_drawdown_recovery_days(equity: pd.Series, drawdown: pd.Series) -> float:
    """Average trough-to-recovery duration in days over COMPLETED drawdowns.

    An episode starts when equity drops below its running max and completes
    when it regains it. A drawdown still under water at the end of the series
    is excluded (its recovery time is unknown, not zero — excluding it is the
    conservative choice for an average, and max drawdown reports the depth).
    """
    under = drawdown < 0
    if not under.any():
        return float("nan")
    recoveries: list[float] = []
    in_episode = False
    trough_time = None
    trough_val = 0.0
    for ts, dd in drawdown.items():
        if dd < 0:
            if not in_episode or dd < trough_val:
                trough_val = dd
                trough_time = ts
            in_episode = True
        elif in_episode:
            recoveries.append((ts - trough_time).total_seconds() / 86400.0)
            in_episode = False
    if not recoveries:
        return float("nan")
    return float(np.mean(recoveries))


def _exposure(index: pd.Index, trades: pd.DataFrame) -> float:
    """Fraction of bars during which a position was held."""
    if not len(trades):
        return 0.0
    in_market = pd.Series(False, index=index)
    last_ts = index[-1]
    for row in trades.itertuples(index=False):
        exit_time = row.exit_time if pd.notna(row.exit_time) else last_ts
        in_market.loc[row.entry_time:exit_time] = True
    return float(in_market.mean())
