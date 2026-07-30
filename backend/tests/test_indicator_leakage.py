"""HONESTY TEST (b): indicators must not leak future data.

Method: compute the indicator on the full series; truncate the input at bar T
and recompute; the value at T must be IDENTICAL. If future bars can change
the past, the indicator is leaking and every backtest built on it is invalid.

Also proves the checker itself has teeth: three deliberately leaky indicators
(centered window, negative shift, full-series normalization) must be caught.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_tool.indicators import atr, check_no_leakage, momentum, rsi, sma
from quant_tool.indicators.leakage import LeakageError
from quant_tool.strategies import STRATEGY_REGISTRY

from conftest import make_ohlcv


@pytest.fixture
def close() -> pd.Series:
    return make_ohlcv(n=300, seed=42)["close"]


# --- the honest indicators must pass at every probe point -------------------

def test_sma_does_not_leak(close):
    """THE headline test: SMA at bar T is identical whether computed on data
    truncated at T or on the full series."""
    check_no_leakage(lambda s: sma(s, 20), close)
    check_no_leakage(lambda s: sma(s, 50), close)


def test_rsi_does_not_leak(close):
    check_no_leakage(lambda s: rsi(s, 14), close)


def test_momentum_does_not_leak(close):
    check_no_leakage(lambda s: momentum(s, 90), close)


def test_atr_does_not_leak():
    df = make_ohlcv(n=300, seed=5)
    check_no_leakage(lambda d: atr(d, 14), df)


def test_all_registered_strategies_indicators_do_not_leak():
    """Every strategy in the registry must expose only causal indicators —
    adding a leaky strategy in the future breaks this test, by design."""
    df = make_ohlcv(n=300, seed=9)
    for name, cls in STRATEGY_REGISTRY.items():
        strategy = cls()
        for ind_name in strategy.indicators(df):
            check_no_leakage(
                lambda d, _n=ind_name, _s=strategy: _s.indicators(d)[_n], df
            )


def test_strategy_signals_do_not_leak():
    """Signals themselves (not just indicators) must be causal too."""
    df = make_ohlcv(n=300, seed=13)
    for name, cls in STRATEGY_REGISTRY.items():
        strategy = cls()
        for which in (0, 1):
            check_no_leakage(
                lambda d, _w=which, _s=strategy: _s.generate_signals(d)[_w].astype(float),
                df,
            )


# --- the checker must CATCH cheaters ----------------------------------------

def test_checker_catches_centered_window(close):
    def centered_sma(s: pd.Series) -> pd.Series:
        return s.rolling(window=21, center=True).mean()

    with pytest.raises(LeakageError):
        check_no_leakage(centered_sma, close)


def test_checker_catches_negative_shift(close):
    def peeking(s: pd.Series) -> pd.Series:
        return s.shift(-1)

    with pytest.raises(LeakageError):
        check_no_leakage(peeking, close)


def test_checker_catches_full_series_normalization(close):
    def full_series_zscore(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / s.std()  # mean/std peek at the whole future

    with pytest.raises(LeakageError):
        check_no_leakage(full_series_zscore, close)
