"""Stock data provider (Tiingo, daily, free tier).

NOTE ON BUILD ORDER: the full Tiingo fetch is intentionally deferred — it is on
the post-review list. What ships now is the *contract*: a daily stock provider
that declares ``periods_per_year = 252`` and refuses unadjusted prices, so the
annualization and adjustment guarantees are real and testable today. The actual
HTTP fetch raises ``NotImplementedError`` rather than returning guessed data.
"""

from __future__ import annotations

import pandas as pd

from quantlab.data.base import Adjustment, AssetDataProvider, ProviderError

#: US equities trade ~252 days/year. Daily stock annualization is 252, not 365.
TRADING_DAYS_PER_YEAR = 252


class TiingoDailyProvider(AssetDataProvider):
    """Daily, split- and dividend-adjusted US equity prices via Tiingo.

    Args:
        require_adjusted: If True (default), the provider only ever yields
            adjusted prices and the engine may rely on that. Backtesting on
            unadjusted stock data requires constructing with
            ``require_adjusted=False`` AND is labelled dangerous downstream.
    """

    def __init__(self, require_adjusted: bool = True, api_key: str | None = None):
        self.name = "tiingo"
        self.timeframe = "1d"
        self.require_adjusted = require_adjusted
        self._api_key = api_key

    @property
    def adjustment(self) -> Adjustment:
        return Adjustment.SPLIT_DIVIDEND if self.require_adjusted else Adjustment.UNADJUSTED

    @property
    def periods_per_year(self) -> float:
        return float(TRADING_DAYS_PER_YEAR)

    def fetch_ohlcv(self, symbol: str, timeframe: str = "1d", *, start, end=None) -> pd.DataFrame:
        if timeframe != "1d":
            raise ValueError("Tiingo free tier provides daily data only.")
        # DEFERRED: real Tiingo HTTP fetch is on the post-review list. We refuse
        # to return fabricated data, so this raises rather than guessing.
        raise NotImplementedError(
            "TiingoDailyProvider.fetch_ohlcv is not implemented yet (deferred to "
            "the post-review milestone). It will use adjClose/adjOpen/... and "
            "assert split+dividend adjustment before returning."
        )

    def assert_adjusted(self) -> None:
        """Refuse to proceed on unadjusted stock data unless explicitly allowed."""
        if not self.require_adjusted:
            raise ProviderError(
                "Refusing to backtest stocks on UNADJUSTED prices — corporate "
                "actions inject fake gaps that corrupt every return. Construct "
                "with require_adjusted=False only if you truly understand this."
            )
