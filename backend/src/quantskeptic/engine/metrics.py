"""Performance metrics, computed honestly.

- The risk-free rate is an explicit input, surfaced on every report.
- Annualization (``periods_per_year``) is an explicit input taken from the
  data provider/timeframe, never a hardcoded 252 or 365.
- Every metric set carries a SAMPLE-SIZE GUARD: below ``min_trades`` closed
  trades the verdict leads with "N too small to trust" — a confident Sharpe
  on 7 trades is noise wearing a suit.
- Metrics that cannot be computed are ``None`` ("not computable"), never a
  guessed number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def sharpe_ratio(
    returns: pd.Series, periods_per_year: float, risk_free_rate: float = 0.0
) -> float | None:
    """Annualized Sharpe ratio. ``returns`` are per-period simple returns.

    ``risk_free_rate`` is ANNUAL and converted to per-period arithmetically.
    Returns None when the standard deviation is zero/undefined.
    """
    r = returns.dropna()
    if len(r) < 2:
        return None
    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period
    std = excess.std(ddof=1)
    if std == 0 or math.isnan(std):
        return None
    return float(excess.mean() / std * math.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series, periods_per_year: float, risk_free_rate: float = 0.0
) -> float | None:
    """Annualized Sortino ratio (full-sample downside deviation).

    Downside deviation uses ALL periods in the denominator count (standard
    definition), so calm streaks do not shrink the denominator optimistically.
    Returns None if there are no downside periods (division by zero).
    """
    r = returns.dropna()
    if len(r) < 2:
        return None
    rf_per_period = risk_free_rate / periods_per_year
    excess = r - rf_per_period
    downside = np.minimum(excess, 0.0)
    dd = math.sqrt(float((downside**2).mean()))
    if dd == 0:
        return None
    return float(excess.mean() / dd * math.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown as a NEGATIVE fraction (e.g. -0.35)."""
    dd = equity / equity.cummax() - 1.0
    return float(dd.min())


def avg_drawdown_recovery_bars(equity: pd.Series) -> tuple[float | None, bool]:
    """Average bars from a peak to full recovery of that peak.

    Only COMPLETED recoveries count. Returns (average or None, currently_in_
    drawdown). An ongoing drawdown is reported as ongoing, not averaged in —
    and not hidden.
    """
    peak = equity.cummax()
    in_dd = equity < peak
    durations: list[int] = []
    start: int | None = None
    vals = in_dd.to_numpy()
    for i, flag in enumerate(vals):
        if flag and start is None:
            start = i - 1 if i > 0 else 0  # drawdown measured from the peak bar
        elif not flag and start is not None:
            durations.append(i - start)
            start = None
    ongoing = start is not None
    if not durations:
        return None, ongoing
    return float(np.mean(durations)), ongoing


@dataclass
class Metrics:
    """One honest metric set (either gross or net of costs)."""

    label: str  # "net" or "gross"
    cagr: float | None
    sharpe: float | None
    sortino: float | None
    max_drawdown: float
    avg_recovery_bars: float | None
    in_open_drawdown: bool
    win_rate: float | None
    profit_factor: float | None
    exposure: float
    n_closed_trades: int
    n_open_trades: int
    total_return: float
    total_fees: float
    total_slippage: float
    risk_free_rate: float
    periods_per_year: float
    min_trades_threshold: int
    extras: dict = field(default_factory=dict)

    @property
    def low_sample(self) -> bool:
        return self.n_closed_trades < self.min_trades_threshold

    def sample_size_verdict(self) -> str:
        if self.low_sample:
            return (
                f"⚠ N TOO SMALL TO TRUST — only {self.n_closed_trades} closed "
                f"trades (threshold {self.min_trades_threshold}). These numbers "
                "have no statistical power; treat every metric below as noise."
            )
        return (
            f"Sample size: {self.n_closed_trades} closed trades "
            f"(≥ {self.min_trades_threshold} threshold)."
        )


def compute_metrics(
    equity: pd.Series,
    trades: pd.DataFrame,
    position_open: pd.Series,
    periods_per_year: float,
    risk_free_rate: float,
    min_trades: int,
    label: str,
) -> Metrics:
    """Compute a :class:`Metrics` set from an equity curve and a trade log.

    Args:
        equity: portfolio value per bar.
        trades: trade log with at least ``net_pnl``, ``fees``,
            ``slippage_cost`` and ``status`` ('closed'/'open') columns.
        position_open: boolean per-bar series, True when a position is held.
        periods_per_year: annualization factor from the data provider.
        risk_free_rate: annual risk-free rate (stated on the report).
        min_trades: sample-size guard threshold.
        label: 'net' or 'gross'.
    """
    returns = equity.pct_change().dropna()
    n_periods = len(returns)

    cagr: float | None = None
    if n_periods > 0 and equity.iloc[0] > 0:
        years = n_periods / periods_per_year
        if years > 0:
            cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)

    closed = trades[trades["status"] == "closed"]
    n_closed = len(closed)
    n_open = len(trades) - n_closed

    win_rate: float | None = None
    profit_factor: float | None = None
    if n_closed > 0:
        pnl = closed["net_pnl"]
        win_rate = float((pnl > 0).mean())
        gross_profit = float(pnl[pnl > 0].sum())
        gross_loss = float(-pnl[pnl < 0].sum())
        if gross_loss > 0:
            profit_factor = gross_profit / gross_loss
        elif gross_profit > 0:
            profit_factor = math.inf  # no losing trades — suspicious at low N
        # else: no wins, no losses -> undefined, stays None

    avg_rec, ongoing = avg_drawdown_recovery_bars(equity)

    return Metrics(
        label=label,
        cagr=cagr,
        sharpe=sharpe_ratio(returns, periods_per_year, risk_free_rate),
        sortino=sortino_ratio(returns, periods_per_year, risk_free_rate),
        max_drawdown=max_drawdown(equity),
        avg_recovery_bars=avg_rec,
        in_open_drawdown=ongoing,
        win_rate=win_rate,
        profit_factor=profit_factor,
        exposure=float(position_open.mean()) if len(position_open) else 0.0,
        n_closed_trades=n_closed,
        n_open_trades=n_open,
        total_return=float(equity.iloc[-1] / equity.iloc[0] - 1.0),
        total_fees=float(trades["fees"].sum()) if len(trades) else 0.0,
        total_slippage=float(trades["slippage_cost"].sum()) if len(trades) else 0.0,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
        min_trades_threshold=min_trades,
    )
