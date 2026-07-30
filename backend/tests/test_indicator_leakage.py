"""HONESTY TEST (b): indicators and strategy signals do not leak the future.

Method: compute on the full series, truncate at bar T, recompute, and demand
the value at T is IDENTICAL. A leaky computation (centered window,
shift(-n), full-series normalization) cannot pass for all T.

Includes canary tests: deliberately leaky indicators MUST be caught,
proving the checker has teeth.
"""

from __future__ import annotations

import pandas as pd
import pytest

from quantskeptic import indicators
from quantskeptic.errors import LeakageError
from quantskeptic.leakage import check_causality
from quantskeptic.strategies import (
    MomentumStrategy,
    RsiMeanReversionStrategy,
    SmaCrossoverStrategy,
)

from conftest import make_ohlcv

MANY_POINTS = list(range(30, 380, 7))  # dense sweep, not just a few spots


# --- The headline case: SMA value at T identical, truncated vs full ---------

def test_sma_does_not_leak_dense_sweep(ohlcv):
    """SMA(20) at bar T is identical whether computed on data truncated at T
    or on the full series — checked across a dense sweep of T."""
    check_causality(
        lambda d: indicators.sma(d["close"], 20),
        ohlcv,
        check_points=MANY_POINTS,
        name="sma(20)",
    )


@pytest.mark.parametrize(
    "name,compute",
    [
        ("sma_50", lambda d: indicators.sma(d["close"], 50)),
        ("rsi_14", lambda d: indicators.rsi(d["close"], 14)),
        ("roc_90", lambda d: indicators.roc(d["close"], 90)),
        ("atr_14", lambda d: indicators.atr(d, 14)),
        ("true_range", lambda d: indicators.true_range(d)),
    ],
)
def test_indicators_do_not_leak(ohlcv, name, compute):
    check_causality(compute, ohlcv, check_points=MANY_POINTS, name=name)


@pytest.mark.parametrize(
    "strategy",
    [
        SmaCrossoverStrategy(fast=20, slow=50),
        RsiMeanReversionStrategy(period=14, oversold=30, exit_level=55),
        MomentumStrategy(lookback=90),
    ],
    ids=lambda s: s.name,
)
def test_strategy_signals_do_not_leak(ohlcv, strategy):
    """The full signal path (indicator -> boolean signal) is causal too."""
    check_causality(
        lambda d: strategy.generate_signals(d).entries,
        ohlcv,
        check_points=MANY_POINTS,
        name=f"{strategy.name} entries",
    )
    check_causality(
        lambda d: strategy.generate_signals(d).exits,
        ohlcv,
        check_points=MANY_POINTS,
        name=f"{strategy.name} exits",
    )


# --- Engine-level teeth: a leaky strategy cannot even be backtested ---------

def test_engine_refuses_leaky_strategy(ohlcv):
    """run_backtest re-verifies causality by default; a strategy that peeks
    at tomorrow's close is refused before a single number is produced."""
    from quantskeptic.engine import run_backtest
    from quantskeptic.strategies.base import Signals, Strategy

    class LeakyStrategy(Strategy):
        name = "leaky"

        def generate_signals(self, d):
            tomorrow_up = d["close"].shift(-1) > d["close"]  # cheating
            entries = tomorrow_up.fillna(False).astype(bool)
            exits = (~tomorrow_up).fillna(False).astype(bool)
            return Signals(entries=entries, exits=exits)

    with pytest.raises(LeakageError):
        run_backtest(ohlcv, LeakyStrategy())


# --- Canaries: the checker must CATCH deliberately leaky computations -------

def test_centered_window_is_caught(ohlcv):
    """A centered moving average peeks forward — must be flagged."""
    with pytest.raises(LeakageError):
        check_causality(
            lambda d: d["close"].rolling(21, center=True, min_periods=1).mean(),
            ohlcv,
            name="centered_ma (canary)",
        )


def test_negative_shift_is_caught(ohlcv):
    """shift(-1) is literally tomorrow's price — must be flagged."""
    with pytest.raises(LeakageError):
        check_causality(
            lambda d: d["close"].shift(-1),
            ohlcv,
            check_points=[100, 200],
            name="shift(-1) (canary)",
        )


def test_full_series_normalization_is_caught(ohlcv):
    """z-scoring by the FULL-sample mean/std leaks the future distribution."""
    with pytest.raises(LeakageError):
        check_causality(
            lambda d: (d["close"] - d["close"].mean()) / d["close"].std(),
            ohlcv,
            name="full-series zscore (canary)",
        )
