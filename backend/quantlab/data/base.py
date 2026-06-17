"""The unified data-provider contract.

`AssetDataProvider` is the single seam that lets the entire engine treat a
crypto pair and an adjusted stock series identically: OHLCV in, a tidy pandas
DataFrame out, plus two pieces of metadata the rest of the system depends on for
*honest* results:

* ``periods_per_year`` — the annualization factor. This is a property of the
  provider/timeframe, NEVER a global constant. Crypto trades 24/7 (365), daily
  stocks (252), intraday derived from bar size and trading hours. A single wrong
  factor silently corrupts every Sharpe and Sortino, so it lives here, next to
  the data that determines it.
* the adjustment that was applied to prices (recorded on the DataFrame), so the
  engine can refuse to backtest stocks on unadjusted data.

Adding a new provider is intended to be trivial: subclass, implement
``fetch_ohlcv`` and ``periods_per_year``, declare your adjustment, done.
"""

from __future__ import annotations

import abc
from enum import Enum

import pandas as pd

#: The canonical column contract. Every provider returns exactly these columns,
#: in this order, with a tz-aware UTC DatetimeIndex named "timestamp".
OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]

#: DataFrame.attrs key under which the applied price adjustment is recorded.
ADJUSTMENT_ATTR = "price_adjustment"
#: DataFrame.attrs key recording the provider/symbol/timeframe provenance.
PROVENANCE_ATTR = "provenance"


class ProviderError(RuntimeError):
    """Raised when data cannot be fetched. We surface this loudly rather than
    returning partial/guessed data — missing data must never be silently
    'filled in'."""


class Adjustment(str, Enum):
    """How prices were adjusted before reaching the engine.

    Unadjusted prices inject fake gaps at every split/dividend and silently
    corrupt every return, so the engine refuses ``UNADJUSTED`` stock data unless
    an explicit override is set.
    """

    #: Crypto: no corporate actions exist, so "raw" prices are already correct.
    NOT_APPLICABLE = "not_applicable"
    #: Stocks: split- and dividend-adjusted (the only honest choice).
    SPLIT_DIVIDEND = "split_dividend"
    #: Stocks: split-adjusted only.
    SPLIT_ONLY = "split_only"
    #: Stocks: raw close. Dangerous — fake gaps at every corporate action.
    UNADJUSTED = "unadjusted"


class AssetDataProvider(abc.ABC):
    """Abstract base for all market-data providers (crypto, stock, ...)."""

    #: Human-readable provider name, used in cache keys and provenance.
    name: str

    @property
    @abc.abstractmethod
    def periods_per_year(self) -> float:
        """Annualization factor for THIS provider/timeframe.

        Never a global constant. See module docstring.
        """

    @property
    @abc.abstractmethod
    def adjustment(self) -> Adjustment:
        """The price adjustment this provider applies to its OHLCV output."""

    @abc.abstractmethod
    def fetch_ohlcv(self, symbol: str, timeframe: str, *, start, end=None) -> pd.DataFrame:
        """Return OHLCV for ``symbol`` over [start, end] at ``timeframe``.

        Implementations MUST return a frame conforming to
        :func:`validate_ohlcv` and SHOULD call :func:`stamp_metadata` so the
        adjustment and provenance travel with the data.
        """

    # --- shared helpers (no subclass should re-implement these) -------------

    def stamp_metadata(self, df: pd.DataFrame, symbol: str, timeframe: str) -> pd.DataFrame:
        """Record adjustment + provenance on the frame's ``attrs``."""
        df.attrs[ADJUSTMENT_ATTR] = self.adjustment.value
        df.attrs[PROVENANCE_ATTR] = {
            "provider": self.name,
            "symbol": symbol,
            "timeframe": timeframe,
            "periods_per_year": self.periods_per_year,
        }
        return df


def validate_ohlcv(df: pd.DataFrame) -> None:
    """Assert a frame honours the OHLCV contract. Fail loud, fail early."""
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise ProviderError(f"OHLCV frame missing columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ProviderError("OHLCV frame must have a DatetimeIndex.")
    if df.index.tz is None:
        raise ProviderError("OHLCV index must be tz-aware (UTC).")
    if not df.index.is_monotonic_increasing:
        raise ProviderError("OHLCV index must be sorted ascending.")
    if df.index.has_duplicates:
        raise ProviderError("OHLCV index contains duplicate timestamps.")


def get_adjustment(df: pd.DataFrame) -> Adjustment:
    """Read back the adjustment recorded on a frame (default UNADJUSTED)."""
    return Adjustment(df.attrs.get(ADJUSTMENT_ATTR, Adjustment.UNADJUSTED.value))


# =============================================================================
# SURVIVORSHIP RISK
# -----------------------------------------------------------------------------
# Single, explicitly named symbols (BTC/USDT, AAPL, ...) are FINE — there is no
# survivorship bias in asking "how did THIS asset behave".
#
# The moment any *universe-screening* feature is added (e.g. "backtest the top
# 50 coins by market cap", "all S&P 500 members") delisted/dead names MUST be
# included, or the results are fiction: you would be testing only the assets
# that happened to survive, which guarantees an optimistic, unrealisable result.
#
# This marker exists so future-me cannot add screening without confronting it.
# Any screening provider MUST document its delisted-name handling right here.
# =============================================================================
