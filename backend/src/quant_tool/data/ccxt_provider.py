"""Crypto OHLCV via ccxt (default exchange: binance).

Crypto markets trade 24/7, so the annualization factor for a daily bar is 365,
not 252 — see :meth:`CcxtProvider.periods_per_year`.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd

from .base import (
    ADJ_NOT_APPLICABLE,
    OHLCV_COLUMNS,
    AssetDataProvider,
    DataUnavailableError,
    timeframe_to_seconds,
)

logger = logging.getLogger(__name__)

#: Seconds in a (non-leap) year; crypto trades every one of them.
_SECONDS_PER_YEAR = 365 * 86400


class CcxtProvider(AssetDataProvider):
    """Fetches OHLCV from a ccxt-supported exchange (default binance)."""

    asset_class = "crypto"

    def __init__(self, exchange_id: str = "binance", cache_dir: Path | None = None) -> None:
        super().__init__(cache_dir=cache_dir)
        self.exchange_id = exchange_id
        self.name = f"ccxt:{exchange_id}"
        self._exchange = getattr(ccxt, exchange_id)({"enableRateLimit": True})

    def periods_per_year(self, timeframe: str) -> float:
        """24/7 market: bars per year = seconds per year / bar seconds.

        '1d' -> 365.0, '1h' -> 8760.0. This is intentionally different from
        the 252 used for daily stock bars.
        """
        return _SECONDS_PER_YEAR / timeframe_to_seconds(timeframe)

    def adjustment(self) -> str:
        return ADJ_NOT_APPLICABLE  # no splits/dividends in spot crypto

    def _fetch_remote(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        step_ms = timeframe_to_seconds(timeframe) * 1000
        since = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        rows: list[list[float]] = []
        try:
            while since < end_ms:
                batch = self._exchange.fetch_ohlcv(
                    symbol, timeframe=timeframe, since=since, limit=1000
                )
                if not batch:
                    break
                rows.extend(batch)
                last_ts = batch[-1][0]
                if last_ts <= since - step_ms:  # no forward progress; bail out
                    break
                since = last_ts + step_ms
        except ccxt.BaseError as exc:
            raise DataUnavailableError(
                f"Could not fetch {symbol} {timeframe} from {self.exchange_id}: {exc}. "
                "No data was substituted — fix connectivity/API access and retry."
            ) from exc

        if not rows:
            raise DataUnavailableError(
                f"{self.exchange_id} returned no OHLCV for {symbol} {timeframe} "
                f"in [{start} .. {end}]. No data was substituted."
            )

        df = pd.DataFrame(rows, columns=["ts", *OHLCV_COLUMNS])
        df = df.drop_duplicates(subset="ts").sort_values("ts")
        df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
        df.index.name = "timestamp"
        df = df.astype(float)

        # HONESTY: drop the still-forming bar. The most recent candle is
        # incomplete until its window ends; its "close" is a moving target and
        # must never be treated as a closed bar by signal logic.
        now_ms = datetime.now(timezone.utc).timestamp() * 1000
        bar_end_ms = df.index.astype("int64") // 1_000_000 + step_ms
        df = df[bar_end_ms <= now_ms]
        return df
