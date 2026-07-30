"""Data provider abstraction.

All market data enters the system through :class:`AssetDataProvider` so that
stocks and crypto share every line of downstream code (engine, metrics,
dashboard). OHLCV in, pandas DataFrame out.

Honesty contracts enforced here:

* Every DataFrame is validated (columns, UTC index, OHLC sanity) before it is
  allowed downstream.
* Every DataFrame carries provenance in ``df.attrs``: provider, symbol,
  timeframe, and — critically for stocks — which price *adjustment* was
  applied. Backtesting stocks on unadjusted prices is refused elsewhere unless
  an explicit override flag is set, because unadjusted prices inject fake gaps
  at every split/dividend and silently corrupt every return.
* Annualization is a property of the provider + timeframe, never a global
  constant. Crypto trades 24/7 (365 d/yr); daily stocks trade ~252 sessions.
  A single wrong factor corrupts every Sharpe/Sortino, so each provider must
  answer :meth:`periods_per_year` itself.

# SURVIVORSHIP RISK ---------------------------------------------------------
# Backtesting *single, explicitly named* symbols is fine. The moment any
# universe-screening feature is added ("top N by volume", "all S&P members"),
# delisted/dead assets MUST be included in the universe as of each historical
# date, or the results are fiction: screening today's survivors guarantees an
# optimistic bias. Do not build screening on top of these providers without
# a point-in-time universe source. This marker is intentionally loud.
# ---------------------------------------------------------------------------
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .cache import ParquetCache

logger = logging.getLogger(__name__)

OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]

#: Values ``df.attrs["adjustment"]`` may take.
ADJ_NOT_APPLICABLE = "not_applicable_crypto"  # no corporate actions exist
ADJ_SPLIT_DIVIDEND = "split_dividend_adjusted"
ADJ_UNADJUSTED = "UNADJUSTED"  # loud on purpose; engine refuses this for stocks


@dataclass(frozen=True)
class FetchResult:
    """A validated OHLCV frame plus cache provenance for honest logging."""

    df: pd.DataFrame
    cache_hit: bool


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate an OHLCV frame or raise ``ValueError``.

    Checks: required columns, tz-aware UTC ``DatetimeIndex``, strictly
    increasing unique index, no negative prices, and ``low <= open/close <= high``.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"OHLCV frame missing columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("OHLCV index must be a DatetimeIndex")
    if df.index.tz is None:
        raise ValueError("OHLCV index must be tz-aware (UTC)")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("OHLCV index must be strictly increasing and unique")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLCV contains non-positive prices")
    bad_hl = (df["high"] < df["low"]).any()
    bad_range = (
        (df["open"] > df["high"]) | (df["open"] < df["low"])
        | (df["close"] > df["high"]) | (df["close"] < df["low"])
    ).any()
    if bad_hl or bad_range:
        raise ValueError("OHLCV violates low <= open/close <= high")
    return df


def timeframe_to_seconds(timeframe: str) -> int:
    """Parse a ccxt-style timeframe ('1m', '4h', '1d', '1w') into seconds."""
    units = {"m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}
    unit = timeframe[-1]
    if unit not in units:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    try:
        n = int(timeframe[:-1])
    except ValueError as exc:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}") from exc
    if n <= 0:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    return n * units[unit]


class DataUnavailableError(RuntimeError):
    """Raised when real market data cannot be fetched.

    The tool NEVER substitutes estimated or synthetic data for a failed
    fetch — callers must surface this error to the user verbatim.
    """


class AssetDataProvider(ABC):
    """Unified interface for market data: OHLCV in, DataFrame out.

    Subclasses implement :meth:`_fetch_remote` and :meth:`periods_per_year`.
    ``fetch_ohlcv`` adds validation, provenance attrs, and parquet caching
    keyed by (provider, symbol, timeframe).
    """

    #: Short identifier used for cache keys and provenance ("ccxt:binance").
    name: str
    #: "crypto" or "stock" — drives annualization and adjustment rules.
    asset_class: str

    def __init__(self, cache_dir: Path | None = None) -> None:
        self._cache = ParquetCache(cache_dir) if cache_dir is not None else ParquetCache()

    # -- abstract ----------------------------------------------------------
    @abstractmethod
    def _fetch_remote(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        """Fetch OHLCV from the remote source. Must return validated columns."""

    @abstractmethod
    def periods_per_year(self, timeframe: str) -> float:
        """Number of bars of ``timeframe`` in a trading year for this asset class.

        This is the annualization factor for Sharpe/Sortino/CAGR. It is a
        method, not a constant: crypto 1d -> 365, stock 1d -> 252, intraday
        derived from bar size and trading hours.
        """

    @abstractmethod
    def adjustment(self) -> str:
        """Which price adjustment this provider's data carries."""

    # -- public ------------------------------------------------------------
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime | None = None,
        use_cache: bool = True,
    ) -> FetchResult:
        """Return validated OHLCV for [start, end] with parquet caching.

        Cache policy: a hit requires the cached frame to cover the requested
        range; otherwise we fetch the full range remotely, merge, and store.
        Cache hits/misses are logged so data provenance is always visible.
        """
        start = _as_utc(start)
        end = _as_utc(end) if end is not None else datetime.now(timezone.utc)
        if start >= end:
            raise ValueError("start must be before end")

        cached = self._cache.load(self.name, symbol, timeframe) if use_cache else None
        if cached is not None and _covers(cached, start, end, timeframe):
            logger.info("CACHE HIT  %s %s %s", self.name, symbol, timeframe)
            df = cached.loc[start:end].copy()
            cache_hit = True
        else:
            logger.info("CACHE MISS %s %s %s -> fetching remote", self.name, symbol, timeframe)
            fresh = self._fetch_remote(symbol, timeframe, start, end)
            merged = fresh if cached is None else _merge(cached, fresh)
            if use_cache:
                self._cache.store(self.name, symbol, timeframe, merged)
            df = merged.loc[start:end].copy()
            cache_hit = False

        validate_ohlcv(df)
        # attrs do not survive parquet round-trips, so (re)apply them here.
        df.attrs.update(
            provider=self.name,
            asset_class=self.asset_class,
            symbol=symbol,
            timeframe=timeframe,
            adjustment=self.adjustment(),
            periods_per_year=self.periods_per_year(timeframe),
        )
        return FetchResult(df=df, cache_hit=cache_hit)


def _as_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _covers(df: pd.DataFrame, start: datetime, end: datetime, timeframe: str) -> bool:
    """True if cached data spans the requested range.

    The right edge is considered covered if the cache reaches within one bar
    of ``end`` (the final bar may legitimately not exist yet).
    """
    if df.empty:
        return False
    step = pd.Timedelta(seconds=timeframe_to_seconds(timeframe))
    return df.index[0] <= start and df.index[-1] >= (pd.Timestamp(end) - 2 * step)


def _merge(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    merged = pd.concat([a, b])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged
