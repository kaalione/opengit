"""Tiingo provider honesty: adjusted prices asserted, EOD liveness, refusals."""

from __future__ import annotations

import types

import pandas as pd
import pytest

from quantskeptic.data.tiingo_provider import TiingoProvider
from quantskeptic.errors import MissingDataError, UnadjustedDataError

START = pd.Timestamp("2023-01-02", tz="UTC")
END = pd.Timestamp("2023-01-10", tz="UTC")


def _rows(adjusted: bool = True) -> list[dict]:
    rows = []
    for d in range(2, 7):
        row = {
            "date": f"2023-01-0{d}T00:00:00.000Z",
            "open": 100.0 + d,
            "high": 105.0 + d,
            "low": 99.0 + d,
            "close": 104.0 + d,
            "volume": 1000,
        }
        if adjusted:
            row |= {
                "adjOpen": 50.0 + d,  # deliberately different from raw
                "adjHigh": 52.5 + d,
                "adjLow": 49.5 + d,
                "adjClose": 52.0 + d,
                "adjVolume": 2000,
            }
        rows.append(row)
    return rows


def _mock_requests(monkeypatch, rows, status=200):
    def fake_get(url, params=None, timeout=None):
        resp = types.SimpleNamespace()
        resp.json = lambda: rows
        resp.raise_for_status = lambda: None
        return resp

    import requests

    monkeypatch.setattr(requests, "get", fake_get)


def test_uses_adjusted_columns_and_records_adjustment(monkeypatch):
    _mock_requests(monkeypatch, _rows(adjusted=True))
    p = TiingoProvider(api_key="test")
    df = p._fetch_raw("AAPL", "1d", START, END)
    # The OHLCV columns are the ADJUSTED series, not the raw ones.
    assert df["open"].iloc[0] == pytest.approx(52.0)  # adjOpen of day 2
    assert df["close"].iloc[0] == pytest.approx(54.0)  # adjClose of day 2
    assert df.attrs["adjustment"] == "split_dividend"
    assert isinstance(df.index, pd.DatetimeIndex) and str(df.index.tz) == "UTC"


def test_refuses_response_without_adjusted_columns(monkeypatch):
    _mock_requests(monkeypatch, _rows(adjusted=False))
    p = TiingoProvider(api_key="test")
    with pytest.raises(UnadjustedDataError, match="REFUSING unadjusted"):
        p._fetch_raw("AAPL", "1d", START, END)


def test_refuses_without_api_key(monkeypatch):
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    p = TiingoProvider(api_key=None)
    with pytest.raises(MissingDataError, match="TIINGO_API_KEY"):
        p._fetch_raw("AAPL", "1d", START, END)


def test_refuses_non_daily_timeframe():
    p = TiingoProvider(api_key="test")
    with pytest.raises(MissingDataError, match="DAILY data only"):
        p._fetch_raw("AAPL", "1h", START, END)


def test_empty_response_refused(monkeypatch):
    _mock_requests(monkeypatch, [])
    p = TiingoProvider(api_key="test")
    with pytest.raises(MissingDataError, match="no bars"):
        p._fetch_raw("AAPL", "1d", START, END)


def test_liveness_is_eod_never_realtime():
    assert TiingoProvider(api_key="x").liveness == "eod"
    assert TiingoProvider(api_key="x").asset_class == "stock"
    assert TiingoProvider(api_key="x").periods_per_year("1d") == 252.0
