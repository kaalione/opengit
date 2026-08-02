"""Data layer: providers return validated OHLCV DataFrames with provenance.

# SURVIVORSHIP RISK
# ------------------
# This layer currently serves SINGLE NAMED SYMBOLS only, which is fine.
# The moment ANY universe-screening feature is added (e.g. "top N by
# volume", "all S&P 500 members"), the universe MUST include delisted /
# removed names as of each historical date, or every screened backtest is
# fiction built on survivors. Do not add screening without solving that.
"""

from .base import AssetDataProvider, annualization_factor, timeframe_to_seconds, validate_ohlcv
from .cache import ParquetCache
from .ccxt_provider import CcxtProvider
from .tiingo_provider import TiingoProvider

__all__ = [
    "AssetDataProvider",
    "CcxtProvider",
    "ParquetCache",
    "TiingoProvider",
    "annualization_factor",
    "timeframe_to_seconds",
    "validate_ohlcv",
]
