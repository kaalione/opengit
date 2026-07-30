"""Probabilistic and Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

A raw Sharpe is near-meaningless without knowing (a) how many returns it is based
on, (b) the non-normality of those returns, and (c) how many strategy
configurations were tried before this one was selected. The more configurations
you try, the higher the Sharpe you expect to find by pure luck.

* **PSR** — Probabilistic Sharpe Ratio: the probability that the true Sharpe
  exceeds a benchmark ``sr_star``, accounting for track-record length, skew, and
  kurtosis of the returns.
* **Expected max Sharpe** — under the null of no skill, the Sharpe you would
  expect the *best* of ``n_trials`` random strategies to show, given the variance
  of Sharpe estimates across those trials.
* **DSR** — Deflated Sharpe Ratio: ``PSR(sr_star = expected_max_sharpe)``. It is
  the probability the strategy's edge is real *after* deflating for the number of
  trials. This is the number to trust, not the raw Sharpe.

All Sharpe values here are **per-period** (non-annualized) — annualization would
cancel in PSR but per-period keeps the skew/kurtosis terms consistent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_MASCHERONI = 0.5772156649015329


def per_period_sharpe(returns: pd.Series) -> float:
    """Non-annualized Sharpe of a return series (mean / std, ddof=1)."""
    r = pd.Series(returns).dropna()
    if len(r) < 2:
        return float("nan")
    std = r.std(ddof=1)
    if std == 0:
        return float("nan")
    return float(r.mean() / std)


def probabilistic_sharpe_ratio(returns: pd.Series, sr_star: float = 0.0) -> float:
    """PSR: P(true per-period Sharpe > sr_star), given the observed track record.

    Uses the observed skewness and kurtosis so fat tails and negative skew
    correctly *reduce* confidence.
    """
    r = pd.Series(returns).dropna()
    n = len(r)
    if n < 3:
        return float("nan")
    sr_hat = per_period_sharpe(r)
    if math.isnan(sr_hat):
        return float("nan")
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0  # pandas .kurt() is excess; PSR wants Pearson (normal=3)
    denom = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat ** 2
    if denom <= 0:
        return float("nan")
    z = (sr_hat - sr_star) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum per-period Sharpe of ``n_trials`` skill-less strategies.

    ``sr_variance`` is the variance of the Sharpe estimates ACROSS the trials.
    With <= 1 trial (or zero variance) there is no selection bias, so the
    benchmark is 0.
    """
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    inv1 = norm.ppf(1.0 - 1.0 / n_trials)
    inv2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return float(math.sqrt(sr_variance) * ((1.0 - EULER_MASCHERONI) * inv1 + EULER_MASCHERONI * inv2))


@dataclass
class DeflatedSharpeResult:
    raw_sharpe_per_period: float
    raw_sharpe_annualized: float
    n_returns: int
    n_trials: int
    sr_variance_across_trials: float
    expected_max_sharpe: float   # the deflation benchmark, sr_star
    psr_vs_zero: float           # P(true SR > 0), ignoring trials
    deflated_sharpe: float       # P(true SR > expected_max), the trusted number

    @property
    def likely_overfit_by_dsr(self) -> bool:
        """DSR below 0.95 means we cannot reject 'this edge is a lucky pick'."""
        return not (self.deflated_sharpe >= 0.95)


def deflated_sharpe_ratio(
    returns: pd.Series,
    *,
    periods_per_year: float,
    n_trials: int,
    trial_sharpes: list[float] | None = None,
    sr_variance: float | None = None,
) -> DeflatedSharpeResult:
    """Compute the full PSR/DSR breakdown.

    Args:
        returns: The selected strategy's per-period return series.
        periods_per_year: Only for reporting the annualized raw Sharpe.
        n_trials: Number of configurations evaluated (selection breadth).
        trial_sharpes: The per-period Sharpe of each trial, if available — used to
            estimate the cross-trial variance honestly. Preferred over sr_variance.
        sr_variance: Explicit cross-trial variance (used if trial_sharpes is None).
    """
    r = pd.Series(returns).dropna()
    sr_pp = per_period_sharpe(r)

    if trial_sharpes is not None and len(trial_sharpes) >= 2:
        clean = [s for s in trial_sharpes if s == s]  # drop NaN
        var = float(np.var(clean, ddof=1)) if len(clean) >= 2 else 0.0
        n_trials = max(n_trials, len(clean))
    elif sr_variance is not None:
        var = sr_variance
    else:
        var = 0.0

    sr_star = expected_max_sharpe(n_trials, var)
    return DeflatedSharpeResult(
        raw_sharpe_per_period=sr_pp,
        raw_sharpe_annualized=sr_pp * math.sqrt(periods_per_year) if sr_pp == sr_pp else float("nan"),
        n_returns=int(len(r)),
        n_trials=int(n_trials),
        sr_variance_across_trials=var,
        expected_max_sharpe=sr_star,
        psr_vs_zero=probabilistic_sharpe_ratio(r, 0.0),
        deflated_sharpe=probabilistic_sharpe_ratio(r, sr_star),
    )
