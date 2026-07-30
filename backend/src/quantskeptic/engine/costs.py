"""Trading cost model: fees + volatility-aware slippage.

RULES (each has a test):

1. Realistic costs are ON by default. Constructing a zero-cost model without
   the explicit ``allow_unrealistic`` flag raises — a zero-cost backtest is
   impossible by accident.
2. Slippage ALWAYS hurts. It is applied by the fill engine adversely (buy
   higher, sell lower), and the fractions produced here are guaranteed
   non-negative and at/above the floor.
3. Slippage is volatility-aware: a fraction of the previous bar's ATR, with
   a floor, because next-bar-open fills land on some of the most volatile
   prints of the session. A flat optimistic constant would understate cost
   exactly when it matters most.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .. import config
from ..errors import UnrealisticCostsError
from ..indicators import atr


@dataclass(frozen=True)
class CostModel:
    """Fees and slippage configuration for a backtest.

    Attributes:
        fees: proportional fee per side (0.001 = 0.1%).
        slippage_atr_fraction: slippage as a fraction of the prior bar's ATR.
        slippage_floor: minimum slippage fraction per fill.
        atr_period: ATR lookback for the slippage model.
        allow_unrealistic: explicit opt-in required for zero/near-zero costs.
    """

    fees: float = config.DEFAULT_FEES
    slippage_atr_fraction: float = config.DEFAULT_SLIPPAGE_ATR_FRACTION
    slippage_floor: float = config.DEFAULT_SLIPPAGE_FLOOR
    atr_period: int = config.DEFAULT_ATR_PERIOD
    allow_unrealistic: bool = False

    def __post_init__(self) -> None:
        if self.fees < 0 or self.slippage_floor < 0 or self.slippage_atr_fraction < 0:
            raise UnrealisticCostsError("Negative costs are never allowed.")
        if not self.allow_unrealistic and (
            self.fees <= 0 or self.slippage_floor <= 0
        ):
            raise UnrealisticCostsError(
                "Zero-cost backtests lie. Set fees > 0 and slippage_floor > 0, "
                "or pass allow_unrealistic=True (CLI: --unrealistic) if you "
                "explicitly want an OPTIMISTIC, unrealistic run."
            )

    def slippage_fractions(self, df: pd.DataFrame) -> pd.Series:
        """Per-bar adverse slippage fraction for fills occurring at that bar's open.

        Uses the ATR as of the PREVIOUS close (shifted, causal): the fill at
        bar T's open may only be costed with information available before T.
        Warm-up bars (no ATR yet) get the floor. Guaranteed >= floor >= 0.
        """
        prior_atr = atr(df, self.atr_period).shift(1)
        frac = (prior_atr * self.slippage_atr_fraction) / df["open"]
        frac = frac.clip(lower=self.slippage_floor)
        frac = frac.fillna(self.slippage_floor)
        assert (frac >= 0).all(), "slippage fraction must never be negative"
        return frac

    def describe(self) -> str:
        tag = " [UNREALISTIC — opted in]" if self.allow_unrealistic else ""
        return (
            f"fees {self.fees:.4%}/side; slippage max({self.slippage_atr_fraction:.0%} "
            f"of ATR({self.atr_period}), floor {self.slippage_floor:.4%}), "
            f"always adverse{tag}"
        )
