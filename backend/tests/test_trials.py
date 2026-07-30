"""Trial registry: cumulative, persistent, honest."""

from __future__ import annotations

import math

from quantlab.validation.trials import TrialRegistry


def test_trials_accumulate_and_persist(tmp_path):
    reg = TrialRegistry(trials_dir=tmp_path)
    reg.record("sma", "BTC/USDT", "1d", [0.1, 0.2])
    reg.record("sma", "BTC/USDT", "1d", [0.3])
    assert reg.count("sma", "BTC/USDT", "1d") == 3

    # A fresh instance reads the same persisted state (survives across sessions).
    reg2 = TrialRegistry(trials_dir=tmp_path)
    assert reg2.count("sma", "BTC/USDT", "1d") == 3
    assert reg2.sharpes("sma", "BTC/USDT", "1d") == [0.1, 0.2, 0.3]


def test_nan_trials_are_skipped(tmp_path):
    reg = TrialRegistry(trials_dir=tmp_path)
    reg.record("rsi", "ETH/USDT", "1d", [0.1, math.nan, 0.2])
    assert reg.count("rsi", "ETH/USDT", "1d") == 2


def test_reset_clears_only_that_key(tmp_path):
    reg = TrialRegistry(trials_dir=tmp_path)
    reg.record("sma", "BTC/USDT", "1d", [0.1])
    reg.record("sma", "ETH/USDT", "1d", [0.2])
    reg.reset("sma", "BTC/USDT", "1d")
    assert reg.count("sma", "BTC/USDT", "1d") == 0
    assert reg.count("sma", "ETH/USDT", "1d") == 1
