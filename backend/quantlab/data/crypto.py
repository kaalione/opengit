"""Crypto data provider backed by ccxt (default exchange: binance).

Crypto trades 24/7, so the daily annualization factor is 365, and intraday
factors are derived from the bar size — never a hard-coded constant.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

import pandas as pd

from quantlab.data.base import (
    OHLCV_COLUMNS,
    Adjustment,
    AssetDataProvider,
    ProviderError,
    validate_ohlcv,
)

# Number of minutes in each ccxt timeframe string we support.
_TIMEFRAME_MINUTES = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "12h": 720,
    "1d": 1440, "1w": 10080,
}

#: Crypto markets are open every minute of the year.
_MINUTES_PER_YEAR_24_7 = 365 * 24 * 60


class CcxtProvider(AssetDataProvider):
    """Fetch OHLCV from any ccxt exchange (binance by default)."""

    def __init__(self, exchange_id: str = "binance", timeframe: str = "1d"):
        if timeframe not in _TIMEFRAME_MINUTES:
            raise ValueError(
                f"Unsupported timeframe {timeframe!r}. "
                f"Supported: {sorted(_TIMEFRAME_MINUTES)}"
            )
        self.exchange_id = exchange_id
        self.timeframe = timeframe
        self.name = f"ccxt:{exchange_id}"
        self._exchange = None  # lazily created; importing must not hit network

    # -- contract ------------------------------------------------------------

    @property
    def adjustment(self) -> Adjustment:
        # Crypto has no splits/dividends; raw prices are already correct.
        return Adjustment.NOT_APPLICABLE

    @property
    def periods_per_year(self) -> float:
        """Derived from the bar size on a 24/7 market — not a constant.

        1d -> 365, 1h -> 8760, etc.
        """
        return _MINUTES_PER_YEAR_24_7 / _TIMEFRAME_MINUTES[self.timeframe]

    # -- fetching ------------------------------------------------------------

    def _get_exchange(self):
        if self._exchange is None:
            try:
                import ccxt
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise ProviderError("ccxt is not installed.") from exc
            if not hasattr(ccxt, self.exchange_id):
                raise ProviderError(f"Unknown ccxt exchange {self.exchange_id!r}.")
            exchange = getattr(ccxt, self.exchange_id)({"enableRateLimit": True})
            # ccxt hard-sets its requests session's trust_env = False, so the
            # session ignores both the HTTPS_PROXY and the REQUESTS_CA_BUNDLE /
            # SSL_CERT_FILE env vars. Behind an egress proxy that re-terminates
            # TLS (corporate networks, sandboxes), that makes every fetch either
            # bypass the proxy or fail cert verification against a private CA.
            # Re-enabling trust_env restores standard requests behaviour, and we
            # point verify at the CA bundle explicitly for good measure. We never
            # disable verification — with no bundle set, ccxt's certifi chain
            # (and, now, any env-configured proxy) stays in effect.
            exchange.session.trust_env = True
            ca_bundle = os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("SSL_CERT_FILE")
            if ca_bundle and os.path.exists(ca_bundle):
                exchange.session.verify = ca_bundle
            self._exchange = exchange
        return self._exchange

    def fetch_ohlcv(self, symbol: str, timeframe: str | None = None, *, start, end=None) -> pd.DataFrame:
        timeframe = timeframe or self.timeframe
        if timeframe != self.timeframe:
            # periods_per_year must match the data we return.
            raise ValueError(
                f"Provider configured for {self.timeframe!r}; got {timeframe!r}. "
                "Create a provider per timeframe so annualization stays correct."
            )

        exchange = self._get_exchange()
        since = _to_millis(start)
        end_ms = _to_millis(end) if end is not None else _now_millis()
        step_ms = _TIMEFRAME_MINUTES[timeframe] * 60_000

        rows: list[list[float]] = []
        cursor = since
        try:
            while cursor < end_ms:
                batch = exchange.fetch_ohlcv(symbol, timeframe, since=cursor, limit=1000)
                if not batch:
                    break
                rows.extend(batch)
                last_ts = batch[-1][0]
                next_cursor = last_ts + step_ms
                if next_cursor <= cursor:  # no progress -> stop to avoid infinite loop
                    break
                cursor = next_cursor
                # Stop once the newest bar reaches the present. We must NOT stop
                # merely because a page came back short: exchanges cap page size
                # very differently (Coinbase 300, Kraken 720, Binance 1000), and
                # a short-but-not-empty page is normal mid-history — treating it
                # as the end silently truncated multi-year fetches to one page.
                if last_ts >= end_ms - step_ms:
                    break
                time.sleep(exchange.rateLimit / 1000)
        except Exception as exc:  # ccxt raises many exception types
            raise ProviderError(
                f"Failed to fetch {symbol} {timeframe} from {self.exchange_id}: {exc}"
            ) from exc

        if not rows:
            raise ProviderError(
                f"No data returned for {symbol} {timeframe} from {self.exchange_id}. "
                "Refusing to continue — missing data is never guessed."
            )

        df = pd.DataFrame(rows, columns=["timestamp", *OHLCV_COLUMNS])
        df = df.drop_duplicates(subset="timestamp").sort_values("timestamp")
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp")
        df = df[(df.index >= _to_dt(start)) & (df.index <= _to_dt(end_ms))]
        df = df[OHLCV_COLUMNS].astype(float)

        validate_ohlcv(df)
        return self.stamp_metadata(df, symbol, timeframe)


# -- small time helpers -------------------------------------------------------

def _to_dt(value) -> pd.Timestamp:
    """Coerce a millis-int or any date-like into a UTC Timestamp."""
    if isinstance(value, (int, float)):
        ts = pd.Timestamp(int(value), unit="ms")
    else:
        ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _to_millis(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return int(ts.timestamp() * 1000)


def _now_millis() -> int:
    return int(datetime.now(timezone.utc).timestamp() * 1000)
