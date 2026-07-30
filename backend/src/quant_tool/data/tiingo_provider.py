"""Stock OHLCV via Tiingo — STUB, deliberately not implemented yet.

Deferred by the build order until phase-1 review. When implemented it MUST
honor these contracts (they are already relied on downstream):

* Use Tiingo's **split- AND dividend-adjusted** columns (adjOpen/adjHigh/
  adjLow/adjClose/adjVolume) and set ``adjustment()`` to
  ``ADJ_SPLIT_DIVIDEND``. Unadjusted prices inject fake gaps at every
  corporate action and silently corrupt every return; the engine refuses
  stock data marked ``ADJ_UNADJUSTED`` unless an explicit override flag is
  passed.
* ``periods_per_year("1d") == 252.0`` (trading sessions), never 365.
* Tiingo free tier is END-OF-DAY: the liveness indicator must cap stock
  freshness at "yesterday's close" and never imply intraday liveness.
* API key from the ``TIINGO_API_KEY`` environment variable (.env).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from .base import ADJ_SPLIT_DIVIDEND, AssetDataProvider


class TiingoProvider(AssetDataProvider):
    """Daily stock data from Tiingo (free tier). NOT IMPLEMENTED YET."""

    asset_class = "stock"
    name = "tiingo"

    def __init__(self, cache_dir: Path | None = None) -> None:
        super().__init__(cache_dir=cache_dir)
        raise NotImplementedError(
            "TiingoProvider is scheduled for the next phase (after phase-1 "
            "review). See module docstring for the contracts it must honor."
        )

    def periods_per_year(self, timeframe: str) -> float:
        if timeframe == "1d":
            return 252.0
        raise NotImplementedError("Intraday stock annualization: derive from trading hours")

    def adjustment(self) -> str:
        return ADJ_SPLIT_DIVIDEND

    def _fetch_remote(
        self, symbol: str, timeframe: str, start: datetime, end: datetime
    ) -> pd.DataFrame:
        raise NotImplementedError
