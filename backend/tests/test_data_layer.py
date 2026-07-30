"""Data-layer contracts: annualization per provider, validation, cache, adjustment guard."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd
import pytest

from quant_tool.data import (
    ADJ_UNADJUSTED,
    CcxtProvider,
    ParquetCache,
    timeframe_to_seconds,
    validate_ohlcv,
)
from quant_tool.data.base import AssetDataProvider
from quant_tool.engine import CostConfig, run_backtest

from conftest import make_ohlcv


def test_crypto_periods_per_year_is_365_not_252():
    p = CcxtProvider("binance")
    assert p.periods_per_year("1d") == pytest.approx(365.0)
    assert p.periods_per_year("1h") == pytest.approx(365.0 * 24)
    assert p.periods_per_year("1w") == pytest.approx(365.0 / 7)


def test_timeframe_parsing():
    assert timeframe_to_seconds("1d") == 86400
    assert timeframe_to_seconds("4h") == 4 * 3600
    assert timeframe_to_seconds("15m") == 900
    with pytest.raises(ValueError):
        timeframe_to_seconds("1x")
    with pytest.raises(ValueError):
        timeframe_to_seconds("0d")


def test_validate_ohlcv_rejects_bad_frames():
    good = make_ohlcv(50)
    validate_ohlcv(good)

    naive = good.copy()
    naive.index = naive.index.tz_localize(None)
    with pytest.raises(ValueError, match="tz-aware"):
        validate_ohlcv(naive)

    broken = good.copy()
    broken.loc[broken.index[3], "high"] = broken["low"].iloc[3] - 1
    with pytest.raises(ValueError, match="high"):
        validate_ohlcv(broken)

    with pytest.raises(ValueError, match="missing columns"):
        validate_ohlcv(good.drop(columns=["volume"]))


class _FakeProvider(AssetDataProvider):
    """Serves a fixed frame; counts remote fetches to observe cache behavior."""

    asset_class = "crypto"
    name = "fake"

    def __init__(self, df: pd.DataFrame, cache_dir) -> None:
        super().__init__(cache_dir=cache_dir)
        self._df = df
        self.remote_calls = 0

    def periods_per_year(self, timeframe: str) -> float:
        return 365.0

    def adjustment(self) -> str:
        return "not_applicable_crypto"

    def _fetch_remote(self, symbol, timeframe, start, end):
        self.remote_calls += 1
        return self._df


def test_cache_miss_then_hit(tmp_path):
    df = make_ohlcv(100)
    provider = _FakeProvider(df, cache_dir=tmp_path)
    start = df.index[0].to_pydatetime()
    end = df.index[-1].to_pydatetime()

    first = provider.fetch_ohlcv("X/Y", "1d", start, end)
    assert not first.cache_hit
    assert provider.remote_calls == 1

    second = provider.fetch_ohlcv("X/Y", "1d", start, end)
    assert second.cache_hit
    assert provider.remote_calls == 1  # served from parquet, no new remote call
    # check_freq=False: parquet does not persist the index's freq attribute
    pd.testing.assert_frame_equal(first.df, second.df, check_freq=False)
    # provenance attrs are re-applied after the parquet round-trip
    assert second.df.attrs["provider"] == "fake"
    assert second.df.attrs["periods_per_year"] == 365.0


def test_engine_refuses_unadjusted_stock_prices():
    df = make_ohlcv(100)
    df.attrs["adjustment"] = ADJ_UNADJUSTED
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    with pytest.raises(ValueError, match="UNADJUSTED"):
        run_backtest(df, entries, exits, costs=CostConfig())
    # explicit override is available but must be spelled out
    run_backtest(df, entries, exits, costs=CostConfig(), allow_unadjusted=True)


def test_engine_requires_periods_per_year():
    df = make_ohlcv(100)
    df.attrs.pop("periods_per_year", None)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    with pytest.raises(ValueError, match="periods_per_year"):
        run_backtest(df, entries, exits, costs=CostConfig())
