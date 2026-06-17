"""Central, explicit configuration for the backtest engine.

Every value here is a *conservative* default. The engine is designed so that
making results look better than reality (zero costs, no slippage, in-sample
reporting) requires an explicit, loud opt-in — never an accident.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostConfig:
    """Trading-cost assumptions. Costs are ON by default and always hurt.

    Attributes:
        fee_per_side: Fractional fee charged on each side of a trade (entry and
            exit are each charged). Default 0.1% (0.001), a realistic taker fee.
        slippage_atr_mult: Slippage is modelled as this multiple of the bar's
            ATR (as a fraction of price), because next-bar *open* fills land on
            some of the most volatile prints of the session. Flat-percentage
            slippage understates this.
        slippage_floor: Minimum slippage fraction, applied even in calm markets.
            Default 0.0005 (~0.05%).
        allow_zero_cost: Guard rail. A zero-cost ("unrealistic") backtest is
            impossible unless this is explicitly set True (the CLI ``--unrealistic``
            flag). Defaults to False.
    """

    fee_per_side: float = 0.001
    slippage_atr_mult: float = 1.0
    slippage_floor: float = 0.0005
    allow_zero_cost: bool = False

    def validate(self) -> None:
        if self.fee_per_side < 0 or self.slippage_floor < 0 or self.slippage_atr_mult < 0:
            raise ValueError("Costs cannot be negative.")
        if not self.allow_zero_cost:
            if self.fee_per_side == 0 and self.slippage_floor == 0:
                raise ValueError(
                    "Refusing to run a zero-cost backtest. Zero costs hide the "
                    "single biggest reason small strategies fail. Pass the "
                    "explicit --unrealistic flag if you really mean it."
                )


@dataclass(frozen=True)
class ReportConfig:
    """Reporting / honesty thresholds.

    Attributes:
        risk_free_rate_annual: Annual risk-free rate assumption used for Sharpe
            and Sortino. Default 0.0. Whatever it is, it is stated on every
            report — never left implicit.
        min_trades_for_confidence: Below this many CLOSED trades, every verdict
            must lead with "N too small to trust — these numbers have no
            statistical power" instead of a confident metric.
    """

    risk_free_rate_annual: float = 0.0
    min_trades_for_confidence: int = 30


# A single, shared disclaimer string. Surfaced on every report and in the
# dashboard — kept visible, never buried.
DISCLAIMER = (
    "DISCLAIMER: Backtested results DO NOT predict future returns. This is NOT "
    "financial advice. This tool performs analysis and decision support only — "
    "it does not place orders. You trade manually and own every decision."
)
