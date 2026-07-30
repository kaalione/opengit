"""Trading cost configuration.

Realistic costs are ON by default and cannot be silently disabled: building a
zero-cost :class:`CostConfig` raises unless ``unrealistic=True`` is passed
explicitly, and every report produced from an unrealistic config is labelled
as such.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostConfig:
    """Fees + volatility-aware slippage model.

    Attributes:
        fee_rate: proportional fee per side (0.001 = 0.1%, the binance spot
            taker default).
        slippage_atr_fraction: slippage as a fraction of the previous bar's
            ATR, expressed relative to the fill price. Next-bar-open fills
            land on some of the most volatile prints of the session, so
            slippage scales with volatility instead of being a flat number.
        slippage_floor: minimum slippage fraction per side (0.0005 = 0.05%).
            Guarantees slippage never rounds down to "free", even in calm
            markets or during the ATR warm-up window.
        atr_period: ATR lookback for the slippage model.
        unrealistic: explicit opt-in required to run with zero costs. A
            zero-cost backtest can only overstate the edge, so it must be
            impossible to run one by accident.
    """

    fee_rate: float = 0.001
    slippage_atr_fraction: float = 0.05
    slippage_floor: float = 0.0005
    atr_period: int = 14
    unrealistic: bool = False

    def __post_init__(self) -> None:
        if self.fee_rate < 0 or self.slippage_atr_fraction < 0 or self.slippage_floor < 0:
            raise ValueError("Costs cannot be negative — that would pay you to trade.")
        if self.atr_period < 1:
            raise ValueError("atr_period must be >= 1")
        if not self.unrealistic:
            if self.fee_rate <= 0:
                raise ValueError(
                    "Zero/absent fees require unrealistic=True. A costless backtest "
                    "can only look better than live trading — opt in explicitly."
                )
            if self.slippage_floor <= 0:
                raise ValueError(
                    "A zero slippage floor allows free fills. Set slippage_floor > 0 "
                    "or opt in with unrealistic=True."
                )

    @property
    def label(self) -> str:
        return "UNREALISTIC (costs disabled by explicit flag)" if self.unrealistic else (
            f"fees {self.fee_rate:.4%}/side, slippage max({self.slippage_atr_fraction:.0%} "
            f"of ATR({self.atr_period}), floor {self.slippage_floor:.4%})/side"
        )
