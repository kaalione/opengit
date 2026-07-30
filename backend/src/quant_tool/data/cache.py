"""Local parquet cache for OHLCV data, keyed by (provider, symbol, timeframe)."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "quant_tool" / "ohlcv"


def _safe(part: str) -> str:
    """Make a cache-key component filesystem-safe ('BTC/USDT' -> 'BTC-USDT')."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", part)


class ParquetCache:
    """Stores one parquet file per (provider, symbol, timeframe)."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_CACHE_DIR
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, provider: str, symbol: str, timeframe: str) -> Path:
        return self.root / f"{_safe(provider)}__{_safe(symbol)}__{_safe(timeframe)}.parquet"

    def load(self, provider: str, symbol: str, timeframe: str) -> pd.DataFrame | None:
        p = self.path(provider, symbol, timeframe)
        if not p.exists():
            return None
        try:
            df = pd.read_parquet(p)
        except Exception:  # corrupt cache file must never block a real fetch
            logger.warning("Cache file unreadable, ignoring: %s", p)
            return None
        if not isinstance(df.index, pd.DatetimeIndex):
            return None
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        return df

    def store(self, provider: str, symbol: str, timeframe: str, df: pd.DataFrame) -> Path:
        p = self.path(provider, symbol, timeframe)
        df.to_parquet(p)
        logger.info("Cached %d rows -> %s", len(df), p)
        return p
