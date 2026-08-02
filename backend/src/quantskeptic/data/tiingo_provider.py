"""US stock OHLCV via Tiingo (free tier: DAILY, end-of-day only).

Honesty notes:

- ADJUSTED PRICES, EXPLICITLY. We use Tiingo's adjOpen/adjHigh/adjLow/
  adjClose/adjVolume columns (split- AND dividend-adjusted) and record
  ``adjustment='split_dividend'``. If the adjusted columns are missing from
  a response, the fetch is REFUSED — unadjusted prices inject fake gaps at
  every corporate action and silently corrupt every return. (The engine
  additionally refuses stock data whose adjustment attr is not
  'split_dividend' unless explicitly overridden.)
- LIVENESS IS END-OF-DAY. The free tier delivers yesterday's close, not
  intraday prices. ``liveness = 'eod'`` so the dashboard caps stock
  freshness at "yesterday's close" instead of implying intraday liveness
  the data cannot deliver.
- Annualization: 252 trading days/year via ``annualization_factor('stock', tf)``.

# SURVIVORSHIP RISK — single named tickers only. See data/__init__.py
# before building any universe screening on top of this.
"""

from __future__ import annotations

import os

import pandas as pd

from ..errors import MissingDataError, UnadjustedDataError
from .base import AssetDataProvider

TIINGO_BASE = "https://api.tiingo.com/tiingo/daily"

_ADJ_COLUMNS = {
    "adjOpen": "open",
    "adjHigh": "high",
    "adjLow": "low",
    "adjClose": "close",
    "adjVolume": "volume",
}


class TiingoProvider(AssetDataProvider):
    """Daily US stock data from Tiingo. Read-only market data; never trades."""

    asset_class = "stock"
    name = "tiingo"
    liveness = "eod"  # free tier is end-of-day; the UI must not imply more

    def __init__(self, api_key: str | None = None, cache=None) -> None:
        super().__init__(cache=cache)
        self.api_key = api_key or os.environ.get("TIINGO_API_KEY", "")

    def _fetch_raw(
        self, symbol: str, timeframe: str, start: pd.Timestamp, end: pd.Timestamp
    ) -> pd.DataFrame:
        if timeframe != "1d":
            raise MissingDataError(
                f"Tiingo free tier provides DAILY data only; got timeframe "
                f"{timeframe!r}. We do not resample daily data into "
                "something it is not."
            )
        if not self.api_key:
            raise MissingDataError(
                "TIINGO_API_KEY is not set (see .env.example). No data was "
                "fabricated."
            )
        import requests

        url = f"{TIINGO_BASE}/{symbol}/prices"
        try:
            resp = requests.get(
                url,
                params={
                    "startDate": start.date().isoformat(),
                    "endDate": end.date().isoformat(),
                    "token": self.api_key,
                    "format": "json",
                },
                timeout=30,
            )
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            raise MissingDataError(
                f"Could not fetch {symbol} from Tiingo: "
                f"{exc.__class__.__name__}: {exc}. No data was fabricated."
            ) from exc
        if not isinstance(rows, list) or not rows:
            raise MissingDataError(
                f"Tiingo returned no bars for {symbol} "
                f"{start.date()}–{end.date()}. No data was fabricated."
            )

        df = pd.DataFrame(rows)
        missing_adj = [c for c in _ADJ_COLUMNS if c not in df.columns]
        if missing_adj:
            raise UnadjustedDataError(
                f"Tiingo response for {symbol} lacks adjusted columns "
                f"{missing_adj}. REFUSING unadjusted stock prices: they "
                "inject fake gaps at every split/dividend."
            )
        df = df[["date", *list(_ADJ_COLUMNS)]].rename(columns=_ADJ_COLUMNS)
        df["date"] = pd.to_datetime(df["date"], utc=True).dt.normalize()
        df = (
            df.set_index("date")
            .sort_index()
            .loc[lambda d: ~d.index.duplicated(keep="first")]
        )
        df.index.name = "timestamp"
        df.attrs["adjustment"] = "split_dividend"
        return df
