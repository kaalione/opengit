"""ANTI-CHEAT TEST (b): indicators do not leak the future.

The SMA's value at bar T must be identical whether computed on data truncated at
T or on the full series. If removing future bars changes the value at T, the
indicator was peeking ahead. The same check covers ATR and every strategy
indicator. Positive controls prove the detector actually catches leakage.
"""

from __future__ import annotations

import pytest

from quantlab.indicators.atr import atr
from quantlab.indicators.base import LeakageError, assert_no_leakage
from quantlab.indicators.momentum import roc
from quantlab.indicators.moving_average import sma
from quantlab.indicators.rsi import rsi
from quantlab.strategies import STRATEGIES
from quantlab.strategies.sma_crossover import SmaCrossover
from tests.conftest import make_ohlcv


def test_sma_does_not_leak():
    df = make_ohlcv(n=300, seed=3)
    # The headline honesty test: SMA value at T is identical truncated vs full.
    assert_no_leakage(lambda d: sma(d, 20), df["close"])
    assert_no_leakage(lambda d: sma(d, 50), df)


def test_atr_does_not_leak():
    df = make_ohlcv(n=300, seed=4)
    assert_no_leakage(lambda d: atr(d, 14), df)


def test_rsi_does_not_leak():
    df = make_ohlcv(n=300, seed=9)
    assert_no_leakage(lambda d: rsi(d, 14), df)


def test_roc_does_not_leak():
    df = make_ohlcv(n=300, seed=10)
    assert_no_leakage(lambda d: roc(d, 30), df)


def test_all_strategy_indicators_do_not_leak():
    df = make_ohlcv(n=400, seed=5)
    for key, cls in STRATEGIES.items():
        strat = cls()  # default params
        for name, fn in strat.indicators():
            assert_no_leakage(fn, df), f"{key}:{name}"


# --- positive controls: the detector must CATCH real leakage ----------------

def test_centered_window_is_caught_as_leakage():
    df = make_ohlcv(n=200, seed=6)
    leaking = lambda s: s["close"].rolling(5, center=True, min_periods=5).mean()
    with pytest.raises(LeakageError):
        assert_no_leakage(leaking, df)


def test_negative_shift_is_caught_as_leakage():
    df = make_ohlcv(n=200, seed=7)
    leaking = lambda s: s["close"].shift(-1)  # uses tomorrow's price today
    with pytest.raises(LeakageError):
        assert_no_leakage(leaking, df)


def test_full_series_normalization_is_caught_as_leakage():
    df = make_ohlcv(n=200, seed=8)
    # Normalizing by the FULL-series mean/std peeks at the future.
    leaking = lambda s: (s["close"] - s["close"].mean()) / s["close"].std()
    with pytest.raises(LeakageError):
        assert_no_leakage(leaking, df)
