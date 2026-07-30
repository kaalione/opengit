"""Performance metrics, computed honestly from real returns.

Annualization always uses the provider's ``periods_per_year`` — never a constant
— so the SAME return stream yields a different Sharpe for crypto (365) vs daily
stocks (252), by exactly the sqrt(365/252) ratio. The risk-free rate is an
explicit input and is reported on every output.

The sample-size guard is first-class: below ``min_trades_for_confidence`` closed
trades, ``is_significant`` is False and the verdict must lead with "N too small
to trust".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantlab.config import ReportConfig


def _rf_per_period(risk_free_rate_annual: float, periods_per_year: float) -> float:
    return (1.0 + risk_free_rate_annual) ** (1.0 / periods_per_year) - 1.0


def sharpe_ratio(returns: pd.Series, periods_per_year: float, risk_free_rate_annual: float = 0.0) -> float:
    """Annualized Sharpe. Annualization factor comes from the data, not a constant."""
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    excess = r - _rf_per_period(risk_free_rate_annual, periods_per_year)
    std = excess.std(ddof=1)
    if std == 0:
        return float("nan")
    return float(excess.mean() / std * math.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, periods_per_year: float, risk_free_rate_annual: float = 0.0) -> float:
    """Annualized Sortino (downside deviation only)."""
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    rf = _rf_per_period(risk_free_rate_annual, periods_per_year)
    excess = r - rf
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf") if excess.mean() > 0 else float("nan")
    downside_dev = math.sqrt((downside ** 2).mean())
    if downside_dev == 0:
        return float("nan")
    return float(excess.mean() / downside_dev * math.sqrt(periods_per_year))


def cagr(equity: pd.Series, periods_per_year: float) -> float:
    eq = pd.Series(equity).dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return float("nan")
    years = (len(eq) - 1) / periods_per_year
    if years <= 0:
        return float("nan")
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0)


def max_drawdown(equity: pd.Series) -> float:
    eq = pd.Series(equity).dropna()
    if eq.empty:
        return float("nan")
    running_max = eq.cummax()
    dd = eq / running_max - 1.0
    return float(dd.min())


def avg_drawdown_recovery_periods(equity: pd.Series) -> float:
    """Average bars to recover from a drawdown (peak -> new peak).

    Only COMPLETED recoveries are counted. If the series ends underwater (a
    drawdown that never recovered), that episode is excluded and, if it is the
    only one, the result is NaN — we never pretend an unrecovered drawdown
    recovered.
    """
    eq = pd.Series(equity).dropna().to_numpy()
    if len(eq) < 2:
        return float("nan")
    running_max = -np.inf
    episode_start = None
    durations = []
    for i, v in enumerate(eq):
        if v >= running_max:
            if episode_start is not None:
                durations.append(i - episode_start)
                episode_start = None
            running_max = v
        else:
            if episode_start is None:
                episode_start = i - 1  # the peak bar
    if not durations:
        return float("nan")
    return float(np.mean(durations))


@dataclass
class Metrics:
    """A full, honest metric set. Carries its own assumptions and significance."""

    # headline performance
    cagr: float
    sharpe: float
    sortino: float
    max_drawdown: float
    avg_drawdown_recovery_periods: float
    total_return: float

    # trade quality
    win_rate: float
    profit_factor: float
    exposure: float
    n_trades: int

    # costs
    total_fees: float
    total_slippage: float
    gross_pnl: float
    net_pnl: float

    # assumptions / honesty
    periods_per_year: float
    risk_free_rate_annual: float
    min_trades_for_confidence: int

    @property
    def is_significant(self) -> bool:
        """False when there are too few trades to trust the numbers."""
        return self.n_trades >= self.min_trades_for_confidence

    @property
    def sample_size_warning(self) -> str | None:
        if self.is_significant:
            return None
        return (
            f"N too small to trust — only {self.n_trades} closed trades "
            f"(< {self.min_trades_for_confidence}). These numbers have no "
            f"statistical power. Treat win rate / Sharpe as noise."
        )


def compute_metrics(result, report: ReportConfig | None = None) -> Metrics:
    """Compute the full metric set from a :class:`BacktestResult`."""
    report = report or ReportConfig()
    return _compute(
        equity=result.portfolio.value(),
        returns=result.returns,
        trades=result.trades,
        in_market=result.in_market,
        periods_per_year=result.periods_per_year,
        total_fees=result.total_fees,
        total_slippage=result.total_slippage,
        gross_pnl=result.gross_pnl,
        net_pnl=result.net_pnl,
        report=report,
    )


def compute_metrics_for_window(result, start, end, report: ReportConfig | None = None) -> Metrics:
    """Compute metrics restricted to timestamps in [start, end).

    Used by walk-forward to measure the IS and OOS segments of a single full run
    without re-fitting — warmup indicators legitimately use earlier bars, but the
    reported numbers cover only the window. Costs/trades are attributed by the
    trade's ENTRY time.
    """
    report = report or ReportConfig()
    equity = pd.Series(result.portfolio.value())
    eq_window = equity[(equity.index >= start) & (equity.index < end)]
    ret_window = pd.Series(result.returns)
    ret_window = ret_window[(ret_window.index >= start) & (ret_window.index < end)]
    im = result.in_market
    im_window = im[(im.index >= start) & (im.index < end)]

    trades = result.trades
    if len(trades):
        mask = (trades["entry_time"] >= start) & (trades["entry_time"] < end)
        tr = trades.loc[mask]
    else:
        tr = trades

    return _compute(
        equity=eq_window,
        returns=ret_window,
        trades=tr,
        in_market=im_window,
        periods_per_year=result.periods_per_year,
        total_fees=float(tr["fees"].sum()) if len(tr) else 0.0,
        total_slippage=float(tr["slippage"].sum()) if len(tr) else 0.0,
        gross_pnl=float(tr["gross_pnl"].sum()) if len(tr) else 0.0,
        net_pnl=float(tr["net_pnl"].sum()) if len(tr) else 0.0,
        report=report,
    )


def _compute(
    *,
    equity,
    returns,
    trades,
    in_market,
    periods_per_year,
    total_fees,
    total_slippage,
    gross_pnl,
    net_pnl,
    report: ReportConfig,
) -> Metrics:
    ppy = periods_per_year
    rf = report.risk_free_rate_annual

    eq = pd.Series(equity).dropna()
    total_return = float(eq.iloc[-1] / eq.iloc[0] - 1.0) if len(eq) >= 2 and eq.iloc[0] > 0 else float("nan")

    if len(trades):
        wins = trades["net_pnl"] > 0
        win_rate = float(wins.mean())
        gross_profit = float(trades.loc[trades["net_pnl"] > 0, "net_pnl"].sum())
        gross_loss = float(-trades.loc[trades["net_pnl"] < 0, "net_pnl"].sum())
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else float("inf")
    else:
        win_rate = float("nan")
        profit_factor = float("nan")

    return Metrics(
        cagr=cagr(eq, ppy),
        sharpe=sharpe_ratio(returns, ppy, rf),
        sortino=sortino_ratio(returns, ppy, rf),
        max_drawdown=max_drawdown(eq),
        avg_drawdown_recovery_periods=avg_drawdown_recovery_periods(eq),
        total_return=total_return,
        win_rate=win_rate,
        profit_factor=profit_factor,
        exposure=float(pd.Series(in_market).mean()) if len(in_market) else float("nan"),
        n_trades=int(len(trades)),
        total_fees=float(total_fees),
        total_slippage=float(total_slippage),
        gross_pnl=float(gross_pnl),
        net_pnl=float(net_pnl),
        periods_per_year=ppy,
        risk_free_rate_annual=rf,
        min_trades_for_confidence=report.min_trades_for_confidence,
    )
