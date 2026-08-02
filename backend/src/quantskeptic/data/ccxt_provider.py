"""Crypto OHLCV via ccxt (default exchange: binance).

Crypto notes:
- Trades 24/7 → annualization uses 365 days/year (see ``annualization_factor``).
- No corporate actions → adjustment is recorded as
  ``"none-required (crypto)"`` and is always acceptable downstream.
- The current, still-forming candle is DROPPED: a bar is only returned once
  it has closed. Acting on an unfinished bar is a form of look-ahead.
"""

from __future__ import annotations

from datetime import timezone

import pandas as pd

from ..errors import MissingDataError
from .base import AssetDataProvider, timeframe_to_seconds


class CcxtProvider(AssetDataProvider):
    """OHLCV provider backed by a ccxt exchange (public endpoints only).

    This class READS market data. It never trades: no API keys with trade
    permission are used or needed.
    """

    asset_class = "crypto"
    liveness = "realtime"  # crypto via ccxt can be genuinely live

    def __init__(self, exchange_id: str = "binance", cache=None) -> None:
        super().__init__(cache=cache)
        self.exchange_id = exchange_id
        self.name = f"ccxt:{exchange_id}"
        self._exchange = None  # lazy so offline use of cache still works

    @property
    def exchange(self):
        if self._exchange is None:
            import ccxt

            self._exchange = getattr(ccxt, self.exchange_id)(
                {"enableRateLimit": True}
            )
        return self._exchange

    def _fetch_raw(
        self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        tf_ms = timeframe_to_seconds(timeframe) * 1000
        since = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        rows: list[list[float]] = []
        try:
            while True:
                batch = self.exchange.fetch_ohlcv(
                    symbol, timeframe=timeframe, since=since, limit=1000
                )
                if not batch:
                    break
                rows.extend(batch)
                last_ts = batch[-1][0]
                if last_ts + tf_ms > end_ms or len(batch) < 2:
                    break
                since = last_ts + tf_ms
        except Exception as exc:  # ccxt raises many network error types
            raise MissingDataError(
                f"Could not fetch {symbol} {timeframe} from {self.name}: "
                f"{exc.__class__.__name__}: {exc}. "
                "No data was fabricated; fix connectivity or use the cache."
            ) from exc
        if not rows:
            raise MissingDataError(
                f"{self.name} returned no bars for {symbol} {timeframe} "
                f"since {start}. No data was fabricated."
            )

        df = pd.DataFrame(
            rows, columns=["ts", "open", "high", "low", "close", "volume"]
        )
        df = df.drop_duplicates(subset="ts", keep="first")
        df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
        df = df.set_index("ts").sort_index()
        df.index.name = "timestamp"

        # Drop the still-forming candle: a bar opened at t is closed only
        # when t + timeframe <= now.
        now = pd.Timestamp.now(tz=timezone.utc)
        closed = df.index + pd.Timedelta(milliseconds=tf_ms) <= now
        df = df.loc[closed]

        df = df.loc[(df.index >= start) & (df.index <= end)]
        df.attrs["adjustment"] = "none-required (crypto)"
        return df
