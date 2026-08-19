"""Pagination must follow full history regardless of an exchange's page cap.

Coinbase caps OHLCV pages at 300, Kraken at ~720, Binance at 1000. A fetch loop
that stops on the first short page silently truncates multi-year requests to a
single page. These tests use a fake exchange to prove we keep paging until we
reach the present, whatever the cap.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from quantlab.data.crypto import CcxtProvider

_DAY_MS = 86_400_000


class FakeCappedExchange:
    """Serves ascending daily bars from a fixed inception, capped per page."""

    rateLimit = 0

    def __init__(self, inception_ms: int, now_ms: int, page_cap: int):
        self.inception_ms = inception_ms
        self.now_ms = now_ms
        self.page_cap = page_cap
        self.calls = 0

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=1000):
        self.calls += 1
        start = max(since, self.inception_ms)
        out = []
        ts = start
        # Honor the page cap AND the caller's limit, whichever is smaller —
        # exactly how a real exchange behaves.
        cap = min(self.page_cap, limit)
        while ts <= self.now_ms and len(out) < cap:
            out.append([ts, 1.0, 1.0, 1.0, 1.0, 1.0])
            ts += _DAY_MS
        return out


def _run(page_cap: int, days: int = 900):
    now = int(datetime(2026, 7, 30, tzinfo=timezone.utc).timestamp() * 1000)
    inception = now - days * _DAY_MS
    provider = CcxtProvider(exchange_id="binance", timeframe="1d")
    provider._exchange = FakeCappedExchange(inception, now, page_cap)
    start = datetime.now(timezone.utc) - timedelta(days=days + 30)
    df = provider.fetch_ohlcv("BTC/USDT", "1d", start=start, end=now)
    return df, provider._exchange


@pytest.mark.parametrize("page_cap", [300, 720, 1000])
def test_pagination_follows_full_history_across_page_caps(page_cap):
    days = 900
    df, ex = _run(page_cap, days=days)
    # We must recover the full ~900-day history, not just a single page.
    assert len(df) >= days - 1, f"truncated to {len(df)} bars with cap {page_cap}"
    # A 300-cap exchange needs several pages; a 1000-cap needs one.
    assert ex.calls >= (days // page_cap)


def test_small_cap_makes_multiple_requests():
    # The regression: cap 300 over 900 days must NOT stop after the first page.
    df, ex = _run(page_cap=300, days=900)
    assert ex.calls >= 3
    assert len(df) >= 899
