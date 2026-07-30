"""Provider-agnostic OHLCV contract.

Everything downstream (indicators, strategies, engine, metrics) consumes the
same shape: a UTC-indexed DataFrame with columns open/high/low/close/volume
and provenance recorded in ``df.attrs``:

- ``provider``: e.g. ``"ccxt:binance"``
- ``symbol``, ``timeframe``, ``asset_class``
- ``adjustment``: which price adjustment was applied. Stocks MUST be
  split- and dividend-adjusted; unadjusted stock data is refused downstream
  unless explicitly overridden (see engine).
- ``periods_per_year``: annualization factor. A property of the
  provider/timeframe, NEVER a global constant — crypto trades 24/7 (365
  d/yr), US stocks ~252 trading days.
- ``fetched_at``: UTC ISO timestamp of the fetch.
- ``cache``: "hit" or "miss" for the serving fetch.

# SURVIVORSHIP RISK — see package docstring in data/__init__.py before
# adding any universe-screening on top of this layer.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..errors import DataIntegrityError

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")

_TIMEFRAME_RE = re.compile(r"^(\d+)([mhdw])$")
_UNIT_SECONDS = {"m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}

# US equities regular session; used only for intraday stock annualization.
STOCK_TRADING_DAYS_PER_YEAR = 252
STOCK_SESSION_SECONDS = int(6.5 * 3600)
CRYPTO_DAYS_PER_YEAR = 365


def timeframe_to_seconds(timeframe: str) -> int:
    """Parse a ccxt-style timeframe ('1m', '4h', '1d', '1w') to seconds."""
    m = _TIMEFRAME_RE.match(timeframe)
    if not m:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    return int(m.group(1)) * _UNIT_SECONDS[m.group(2)]


def annualization_factor(asset_class: str, timeframe: str) -> float:
    """Periods per year for (asset_class, timeframe).

    Crypto trades 24/7: a 1d bar occurs 365 times a year. US stocks trade
    ~252 sessions a year; intraday stock bars are derived from the 6.5h
    regular session. A single wrong factor silently corrupts every Sharpe
    and Sortino, which is why this lives here and is tested, not sprinkled
    as ``252`` literals around the codebase.
    """
    tf_sec = timeframe_to_seconds(timeframe)
    if asset_class == "crypto":
        return CRYPTO_DAYS_PER_YEAR * 86400 / tf_sec
    if asset_class == "stock":
        if tf_sec >= 86400:
            # Daily and above: bars per year = 252 / (days per bar).
            return STOCK_TRADING_DAYS_PER_YEAR / (tf_sec / 86400)
        # Intraday: bars per session * sessions per year.
        return (STOCK_SESSION_SECONDS / tf_sec) * STOCK_TRADING_DAYS_PER_YEAR
    raise ValueError(f"Unknown asset class: {asset_class!r}")


def validate_ohlcv(df: pd.DataFrame) -> None:
    """Validate an OHLCV frame; raise :class:`DataIntegrityError` on any issue.

    We refuse bad data instead of repairing it silently — a repaired series
    is a guessed series.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataIntegrityError(f"Missing columns: {missing}")
    if df.empty:
        raise DataIntegrityError("OHLCV frame is empty.")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataIntegrityError("Index must be a DatetimeIndex.")
    if df.index.tz is None:
        raise DataIntegrityError("Index must be timezone-aware (UTC).")
    if not df.index.is_monotonic_increasing:
        raise DataIntegrityError("Index must be sorted ascending.")
    if df.index.has_duplicates:
        raise DataIntegrityError("Index contains duplicate timestamps.")
    ohlc = df[["open", "high", "low", "close"]]
    if ohlc.isna().any().any():
        n = int(ohlc.isna().any(axis=1).sum())
        raise DataIntegrityError(
            f"{n} bars have NaN in OHLC. We do not fill gaps by guessing; "
            "fix the source or exclude the range explicitly."
        )
    if (ohlc <= 0).any().any():
        raise DataIntegrityError("Non-positive prices found.")
    bad_hl = ~(
        (df["high"] >= df[["open", "close", "low"]].max(axis=1))
        & (df["low"] <= df[["open", "close", "high"]].min(axis=1))
    )
    if bad_hl.any():
        raise DataIntegrityError(
            f"{int(bad_hl.sum())} bars violate high >= open/close/low or "
            "low <= open/close/high."
        )
    if (df["volume"] < 0).any():
        raise DataIntegrityError("Negative volume found.")


class AssetDataProvider(ABC):
    """Unified interface for all market-data providers.

    Subclasses implement :meth:`_fetch_raw`; the public :meth:`get_ohlcv`
    adds caching, validation, and provenance so downstream code never sees
    unvalidated or unattributed data.
    """

    #: "crypto" or "stock"; drives annualization and liveness semantics.
    asset_class: str

    #: e.g. "ccxt:binance", "tiingo".
    name: str

    def __init__(self, cache: "ParquetCache | None" = None) -> None:
        from .cache import ParquetCache  # local import to avoid cycle

        self.cache = cache if cache is not None else ParquetCache()

    @abstractmethod
    def _fetch_raw(
        self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        """Fetch OHLCV from the source. Must return only CLOSED bars.

        Must set ``df.attrs['adjustment']`` describing which price
        adjustment was applied.
        """

    def periods_per_year(self, timeframe: str) -> float:
        """Annualization factor for this provider's asset class."""
        return annualization_factor(self.asset_class, timeframe)

    def get_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: pd.Timestamp,
        end: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Return validated OHLCV for [start, end] with provenance attrs.

        Serves from the parquet cache when it covers the requested range;
        otherwise fetches, caches, and reports the miss. Cache status is
        logged and recorded in ``df.attrs['cache']``.
        """
        now = pd.Timestamp.now(tz=timezone.utc)
        if end is None:
            end = now
        start = pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tz is None else pd.Timestamp(start)
        end = pd.Timestamp(end).tz_localize("UTC") if pd.Timestamp(end).tz is None else pd.Timestamp(end)

        tf_sec = timeframe_to_seconds(timeframe)
        # Last bar that must already be CLOSED at `end`.
        last_needed_open = (
            end.floor(f"{tf_sec}s") - pd.Timedelta(seconds=tf_sec)
            if end >= now - pd.Timedelta(seconds=1)
            else end
        )

        cached, meta = self.cache.load(self.name, symbol, timeframe)
        cache_status = "miss"
        if cached is not None and not cached.empty:
            covers_start = cached.index[0] <= start
            covers_end = cached.index[-1] >= last_needed_open
            if covers_start and covers_end:
                cache_status = "hit"
                df = cached
                adjustment = meta.get("adjustment", "unknown")
            else:
                df, adjustment = self._fetch_and_store(symbol, timeframe, start, end)
        else:
            df, adjustment = self._fetch_and_store(symbol, timeframe, start, end)

        out = df.loc[(df.index >= start) & (df.index <= end)].copy()
        validate_ohlcv(out)
        out.attrs.update(
            {
                "provider": self.name,
                "symbol": symbol,
                "timeframe": timeframe,
                "asset_class": self.asset_class,
                "adjustment": adjustment,
                "periods_per_year": self.periods_per_year(timeframe),
                "fetched_at": now.isoformat(),
                "cache": cache_status,
            }
        )
        print(
            f"[data] {self.name} {symbol} {timeframe}: cache "
            f"{cache_status.upper()}, {len(out)} bars "
            f"{out.index[0].date()} → {out.index[-1].date()}"
        )
        return out

    def _fetch_and_store(
        self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> tuple[pd.DataFrame, str]:
        df = self._fetch_raw(symbol, timeframe, start, end)
        validate_ohlcv(df)
        adjustment = df.attrs.get("adjustment")
        if adjustment is None:
            raise DataIntegrityError(
                f"Provider {self.name} did not declare a price adjustment. "
                "Every provider must state what adjustment was applied."
            )
        self.cache.save(
            self.name,
            symbol,
            timeframe,
            df,
            meta={
                "adjustment": adjustment,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        return df, adjustment
