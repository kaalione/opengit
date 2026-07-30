"""Local parquet cache for OHLCV data.

Keyed by (provider, symbol, timeframe). Each entry is a parquet file plus a
sidecar JSON with provenance metadata (adjustment applied, fetch time), since
``DataFrame.attrs`` does not survive a parquet round-trip.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

DEFAULT_CACHE_DIR = Path(".cache/quantskeptic")


def _sanitize(part: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", part)


class ParquetCache:
    """Filesystem cache: one parquet + one meta JSON per (provider, symbol, timeframe)."""

    def __init__(self, directory: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.directory = Path(directory)

    def _base_path(self, provider: str, symbol: str, timeframe: str) -> Path:
        key = "_".join(_sanitize(p) for p in (provider, symbol, timeframe))
        return self.directory / key

    def load(
        self, provider: str, symbol: str, timeframe: str
    ) -> tuple[pd.DataFrame | None, dict]:
        """Return (frame, meta) or (None, {}) when absent/unreadable."""
        base = self._base_path(provider, symbol, timeframe)
        pq = base.with_suffix(".parquet")
        meta_path = base.with_suffix(".meta.json")
        if not pq.exists():
            return None, {}
        try:
            df = pd.read_parquet(pq)
            meta = (
                json.loads(meta_path.read_text()) if meta_path.exists() else {}
            )
        except Exception:
            # A corrupt cache entry must never poison results — treat as miss.
            return None, {}
        if not isinstance(df.index, pd.DatetimeIndex):
            return None, {}
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        return df, meta

    def save(
        self,
        provider: str,
        symbol: str,
        timeframe: str,
        df: pd.DataFrame,
        meta: dict | None = None,
    ) -> Path:
        """Persist frame + metadata; returns the parquet path."""
        base = self._base_path(provider, symbol, timeframe)
        base.parent.mkdir(parents=True, exist_ok=True)
        pq = base.with_suffix(".parquet")
        df.to_parquet(pq)
        base.with_suffix(".meta.json").write_text(json.dumps(meta or {}, indent=2))
        return pq
