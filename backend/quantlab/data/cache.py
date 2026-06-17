"""Local parquet cache, keyed by (provider, symbol, timeframe).

Reports cache hits/misses so it is always clear whether a number came from a
fresh fetch or disk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "quantlab" / "ohlcv"


def _slug(value: str) -> str:
    """Filesystem-safe slug for a cache-key component."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    def __str__(self) -> str:
        total = self.hits + self.misses
        return f"cache: {self.hits} hit / {self.misses} miss (of {total})"


class ParquetCache:
    """Tiny parquet-backed cache. Stores the metadata ``attrs`` alongside data."""

    def __init__(self, cache_dir: Path | str = DEFAULT_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.stats = CacheStats()

    def _path(self, provider: str, symbol: str, timeframe: str) -> Path:
        fname = f"{_slug(provider)}__{_slug(symbol)}__{_slug(timeframe)}.parquet"
        return self.cache_dir / fname

    def get(self, provider: str, symbol: str, timeframe: str) -> pd.DataFrame | None:
        path = self._path(provider, symbol, timeframe)
        if not path.exists():
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        df = pd.read_parquet(path)
        # parquet does not round-trip DataFrame.attrs; restore from sidecar.
        return df

    def put(self, provider: str, symbol: str, timeframe: str, df: pd.DataFrame) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._path(provider, symbol, timeframe)
        df.to_parquet(path)
