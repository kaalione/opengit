"""Annualization is a property of provider/timeframe, never a global constant.

The required proof: the SAME synthetic return stream annualized as crypto
(365) vs daily stocks (252) yields Sharpe ratios differing by exactly
sqrt(365/252)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from quantskeptic.data.base import annualization_factor, timeframe_to_seconds
from quantskeptic.engine.metrics import sharpe_ratio


def test_crypto_vs_stock_sharpe_ratio_is_sqrt_365_over_252():
    rng = np.random.default_rng(123)
    returns = pd.Series(rng.normal(0.0005, 0.015, 1000))
    crypto_ppy = annualization_factor("crypto", "1d")
    stock_ppy = annualization_factor("stock", "1d")
    s_crypto = sharpe_ratio(returns, crypto_ppy)
    s_stock = sharpe_ratio(returns, stock_ppy)
    assert s_crypto / s_stock == pytest.approx(math.sqrt(365 / 252), rel=1e-12)


def test_crypto_periods_per_year():
    assert annualization_factor("crypto", "1d") == 365.0
    assert annualization_factor("crypto", "1h") == 365.0 * 24
    assert annualization_factor("crypto", "4h") == 365.0 * 6


def test_stock_periods_per_year():
    assert annualization_factor("stock", "1d") == 252.0
    # Intraday stock bars derive from the 6.5h regular session.
    assert annualization_factor("stock", "1h") == pytest.approx(6.5 * 252)
    assert annualization_factor("stock", "30m") == pytest.approx(13 * 252)


def test_unknown_asset_class_refused():
    with pytest.raises(ValueError):
        annualization_factor("bond", "1d")


def test_timeframe_parsing():
    assert timeframe_to_seconds("1m") == 60
    assert timeframe_to_seconds("4h") == 4 * 3600
    assert timeframe_to_seconds("1d") == 86400
    assert timeframe_to_seconds("1w") == 7 * 86400
    with pytest.raises(ValueError):
        timeframe_to_seconds("1y")
