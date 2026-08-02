"""Deflated Sharpe Ratio (Bailey & López de Prado, 2014).

A raw Sharpe is near-meaningless without knowing how many parameter
configurations were tried: the best of N random strategies has a high
*expected* maximum Sharpe under pure chance. The DSR asks: what is the
probability that the observed Sharpe exceeds the Sharpe one would expect
from the LUCKIEST of N skill-less trials?

- ``expected_max_sharpe`` gives E[max SR] of N zero-skill trials whose SR
  estimates have variance ``var_sharpe`` (per-period units).
- ``probabilistic_sharpe`` (PSR) gives P[true SR > benchmark] accounting for
  the sample length and the non-normality of returns.
- ``deflated_sharpe`` = PSR with the expected-max benchmark.

All Sharpe inputs here are PER-PERIOD (non-annualized); annualized Sharpes
are for humans, the statistics run on per-period estimates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import pandas as pd

_NORMAL = NormalDist()
EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """E[max SR] across ``n_trials`` skill-less trials (per-period units).

    Bailey & López de Prado: E[max] ≈ sqrt(V) * ((1-γ)·Z(1-1/N) + γ·Z(1-1/(N·e))).
    With one trial (or zero variance across trials) the benchmark is 0 —
    nothing was selected, nothing to deflate.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1 or var_sharpe <= 0:
        return 0.0
    z1 = _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(var_sharpe) * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def probabilistic_sharpe(
    sharpe_hat: float,
    benchmark: float,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    """P[true per-period SR > benchmark] given the estimate and sample stats.

    ``kurtosis`` is the NON-excess kurtosis (normal = 3). Returns a
    probability in [0, 1].
    """
    if n_obs < 2:
        raise ValueError("Need at least 2 observations")
    denom = 1.0 - skew * sharpe_hat + ((kurtosis - 1.0) / 4.0) * sharpe_hat**2
    if denom <= 0:
        # Extreme non-normality; the estimate's variance is undefined.
        # Report the conservative answer rather than a fabricated one.
        return 0.0
    z = (sharpe_hat - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom)
    return _NORMAL.cdf(z)


@dataclass(frozen=True)
class DeflatedSharpe:
    """Raw vs deflated view of one strategy's Sharpe."""

    sharpe_annualized: float
    sharpe_per_period: float
    n_trials: int
    n_obs: int
    var_sharpe_across_trials: float
    expected_max_sharpe: float
    dsr_probability: float  # P[true SR > expected max of N skill-less trials]

    @property
    def significant(self) -> bool:
        """Conventional 95% bar. Below it: the Sharpe is explainable by
        selection luck across the trials that were run."""
        return self.dsr_probability >= 0.95

    def describe(self) -> str:
        verdict = (
            "PASSES the 95% deflation bar"
            if self.significant
            else "NOT significant — explainable by selection luck"
        )
        return (
            f"raw Sharpe {self.sharpe_annualized:.3f} (annualized); after "
            f"deflating for {self.n_trials} trials over {self.n_obs} bars: "
            f"P[skill] = {self.dsr_probability:.1%} → {verdict}."
        )


def deflated_sharpe(
    returns: pd.Series,
    periods_per_year: float,
    n_trials: int,
    trial_sharpes_per_period: list[float] | None = None,
) -> DeflatedSharpe | None:
    """Compute the DSR for a per-period return series.

    ``trial_sharpes_per_period``: per-period Sharpe estimates of ALL trials
    evaluated during selection (used for the cross-trial variance). If not
    provided, falls back to the estimator variance implied by this series's
    own sample moments — still better than pretending N=1.
    Returns None when the Sharpe itself is not computable (no guessing).
    """
    r = returns.dropna()
    n_obs = len(r)
    if n_obs < 2:
        return None
    std = r.std(ddof=1)
    if std == 0 or math.isnan(std):
        return None
    sr = float(r.mean() / std)
    skew = float(r.skew()) if n_obs > 2 else 0.0
    kurt = float(r.kurt()) + 3.0 if n_obs > 3 else 3.0  # pandas kurt is excess

    if trial_sharpes_per_period is not None and len(trial_sharpes_per_period) > 1:
        s = pd.Series(trial_sharpes_per_period)
        var_sharpe = float(s.var(ddof=1))
    else:
        # Estimator variance of a single SR estimate (Lo, 2002 approx).
        var_sharpe = (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * sr**2) / max(
            n_obs - 1, 1
        )
        var_sharpe = max(var_sharpe, 0.0)

    benchmark = expected_max_sharpe(n_trials, var_sharpe)
    prob = probabilistic_sharpe(sr, benchmark, n_obs, skew, kurt)
    return DeflatedSharpe(
        sharpe_annualized=sr * math.sqrt(periods_per_year),
        sharpe_per_period=sr,
        n_trials=n_trials,
        n_obs=n_obs,
        var_sharpe_across_trials=var_sharpe,
        expected_max_sharpe=benchmark,
        dsr_probability=prob,
    )
