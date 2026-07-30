"""Data-layer honesty: validation refuses bad data; cache round-trips with
provenance; unadjusted stock data is refused by the engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantskeptic.data import ParquetCache, validate_ohlcv
from quantskeptic.engine import run_backtest
from quantskeptic.errors import DataIntegrityError, UnadjustedDataError
from quantskeptic.strategies import SmaCrossoverStrategy

from conftest import make_ohlcv


def test_valid_frame_passes(ohlcv):
    validate_ohlcv(ohlcv)  # no raise


def test_nan_close_refused(ohlcv):
    bad = ohlcv.copy()
    bad.loc[bad.index[10], "close"] = np.nan
    with pytest.raises(DataIntegrityError, match="NaN"):
        validate_ohlcv(bad)


def test_duplicate_timestamps_refused(ohlcv):
    bad = pd.concat([ohlcv, ohlcv.iloc[[5]]]).sort_index()
    with pytest.raises(DataIntegrityError, match="duplicate"):
        validate_ohlcv(bad)


def test_unsorted_index_refused(ohlcv):
    bad = ohlcv.iloc[::-1]
    with pytest.raises(DataIntegrityError, match="sorted"):
        validate_ohlcv(bad)


def test_naive_timestamps_refused(ohlcv):
    bad = ohlcv.copy()
    bad.index = bad.index.tz_localize(None)
    with pytest.raises(DataIntegrityError, match="timezone"):
        validate_ohlcv(bad)


def test_ohlc_relation_violation_refused(ohlcv):
    bad = ohlcv.copy()
    bad.loc[bad.index[3], "high"] = bad["low"].iloc[3] - 1
    with pytest.raises(DataIntegrityError):
        validate_ohlcv(bad)


def test_cache_round_trip_with_meta(tmp_path, ohlcv):
    cache = ParquetCache(tmp_path)
    cache.save("ccxt:binance", "BTC/USDT", "1d", ohlcv, meta={"adjustment": "x"})
    loaded, meta = cache.load("ccxt:binance", "BTC/USDT", "1d")
    assert loaded is not None
    assert meta["adjustment"] == "x"
    pd.testing.assert_frame_equal(loaded, ohlcv, check_freq=False)


def test_cache_miss_returns_none(tmp_path):
    cache = ParquetCache(tmp_path)
    loaded, meta = cache.load("ccxt:binance", "NOPE/USD", "1d")
    assert loaded is None and meta == {}


def test_unadjusted_stock_data_refused_by_engine():
    df = make_ohlcv(n=300, asset_class="stock", timeframe="1d")
    df.attrs["adjustment"] = "unadjusted"
    with pytest.raises(UnadjustedDataError):
        run_backtest(df, SmaCrossoverStrategy(), verify_causality=False)
    # Explicit override works — and only explicit.
    result = run_backtest(
        df, SmaCrossoverStrategy(), verify_causality=False, allow_unadjusted=True
    )
    assert result.provenance["adjustment"] == "unadjusted"


def test_missing_provenance_refused(ohlcv):
    df = ohlcv.copy()
    df.attrs = {}
    with pytest.raises(DataIntegrityError, match="provenance"):
        run_backtest(df, SmaCrossoverStrategy(), verify_causality=False)
