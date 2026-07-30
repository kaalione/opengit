"""The backtest engine (vectorbt-backed) with anti-cheating rules enforced.

EXECUTION RULE (tested, non-negotiable):
    Signals are decided at bar T's CLOSE. Fills happen at bar T+1's OPEN,
    with adverse slippage. Never at the same bar's close. The engine shifts
    every signal by exactly one bar before handing it to vectorbt with
    ``price=open``. A signal on the last bar can never fill — there is no
    next open to fill at.

Also enforced here:
- Strategy causality is re-verified (truncation invariance) before every
  run — an accidentally leaky strategy fails loudly, not silently.
- Costs default to realistic (see CostModel); the gross (zero-cost) curve is
  computed only as an internal COST-ATTRIBUTION baseline and is always
  labelled gross.
- Per-trade fees and slippage are logged separately, and the decomposition
  gross - fees - slippage == net is asserted against vectorbt's own P&L.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .. import config
from ..data.base import timeframe_to_seconds, validate_ohlcv
from ..errors import DataIntegrityError, UnadjustedDataError
from ..leakage import check_causality
from ..strategies.base import Strategy
from .costs import CostModel
from .metrics import Metrics, compute_metrics

EXECUTION_RULE = (
    "Signals decided on bar close; fills at NEXT bar's open with adverse "
    "slippage (no same-bar-close execution possible)."
)

#: Stock adjustments accepted without an explicit override.
ACCEPTED_ADJUSTMENTS_STOCK = ("split_dividend",)


@dataclass
class BacktestResult:
    """Everything a report needs; the frontend only displays, never recomputes."""

    provenance: dict[str, Any]
    strategy: str
    execution_rule: str
    cost_model: str
    risk_free_rate: float
    init_cash: float
    net: Metrics
    gross: Metrics
    trades: pd.DataFrame
    equity_net: pd.Series
    equity_gross: pd.Series
    verdict: list[str]
    disclaimer: str = config.DISCLAIMER


def _shift_for_execution(signal: pd.Series) -> pd.Series:
    """THE anti-cheating shift: a signal decided at bar T's close becomes an
    order for bar T+1. vectorbt then fills it at that bar's OPEN
    (``price=open``). fill_value=False: nothing can fill on the first bar,
    and a signal on the last bar is dropped (no next open exists)."""
    return signal.shift(1, fill_value=False)


def _build_trade_log(
    records: pd.DataFrame, open_: pd.Series, close: pd.Series, init_cash: float
) -> pd.DataFrame:
    """Decompose each trade into gross / fees / slippage / net.

    Raw reference prices are the UNSLIPPED next-bar opens; the difference to
    the actual fill price is the slippage cost. For still-open trades the
    exit leg is marked-to-market at the last close with no exit costs yet.
    Asserts the decomposition matches vectorbt's own pnl.
    """
    rows = []
    idx = open_.index
    for rec in records.itertuples(index=False):
        is_closed = int(rec.status) == 1
        size = float(rec.size)
        raw_entry = float(open_.iloc[int(rec.entry_idx)])
        entry_slip = (float(rec.entry_price) - raw_entry) * size
        if is_closed:
            raw_exit = float(open_.iloc[int(rec.exit_idx)])
            exit_slip = (raw_exit - float(rec.exit_price)) * size
            gross = (raw_exit - raw_entry) * size
        else:
            raw_exit = float(close.iloc[-1])  # mark-to-market, not a fill
            exit_slip = 0.0
            gross = (raw_exit - raw_entry) * size
        fees = float(rec.entry_fees) + float(rec.exit_fees)
        slippage_cost = entry_slip + exit_slip
        net = gross - fees - slippage_cost
        if abs(net - float(rec.pnl)) > max(1e-6 * init_cash, 1e-9):
            raise AssertionError(
                "Trade P&L decomposition (gross - fees - slippage) does not "
                f"match engine pnl: {net} vs {rec.pnl}. Refusing to report "
                "numbers that do not reconcile."
            )
        rows.append(
            {
                "entry_time": idx[int(rec.entry_idx)],
                "exit_time": idx[int(rec.exit_idx)] if is_closed else pd.NaT,
                "size": size,
                "raw_entry_open": raw_entry,
                "entry_fill": float(rec.entry_price),
                "raw_exit_open": raw_exit if is_closed else np.nan,
                "exit_fill": float(rec.exit_price) if is_closed else np.nan,
                "gross_pnl": gross,
                "fees": fees,
                "slippage_cost": slippage_cost,
                "net_pnl": net,
                "status": "closed" if is_closed else "open",
            }
        )
    cols = [
        "entry_time", "exit_time", "size", "raw_entry_open", "entry_fill",
        "raw_exit_open", "exit_fill", "gross_pnl", "fees", "slippage_cost",
        "net_pnl", "status",
    ]
    return pd.DataFrame(rows, columns=cols)


def _position_open(pf) -> pd.Series:
    assets = pf.assets() if hasattr(pf, "assets") else pf.asset_flow().cumsum()
    return assets > 0


def _verdict(net: Metrics) -> list[str]:
    """Interpret the cost attribution. Sample-size warning always leads.

    Gross vs net are compared on the SAME trade set (the net run's trades,
    decomposed), so the comparison is a true attribution, not two different
    position sizings.
    """
    lines = [net.sample_size_verdict()]
    total_gross = float(net.extras.get("sum_trade_gross", 0.0))
    total_net = float(net.extras.get("sum_trade_net", 0.0))
    if net.n_closed_trades == 0:
        lines.append("No closed trades — nothing to evaluate.")
        return lines
    if total_gross <= 0:
        lines.append(
            "NO EDGE — gross P&L (before any costs) is not positive. The "
            "strategy is bad; sizing or cost tweaks won't fix it."
        )
    elif total_net <= 0:
        lines.append(
            "EDGE EATEN BY COSTS — gross P&L is positive but net is not. "
            "Fees/slippage exceed the edge at this trade frequency/size."
        )
    else:
        lines.append(
            "Net positive after costs on this history. That is NOT a "
            "prediction — see disclaimer, and validate live."
        )
    if total_gross > 0:
        drag = (net.total_fees + net.total_slippage) / total_gross
        lines.append(
            f"Cost drag: fees {net.total_fees:.2f} + slippage "
            f"{net.total_slippage:.2f} = {drag:.1%} of gross trade P&L."
        )
    return lines


def run_backtest(
    df: pd.DataFrame,
    strategy: Strategy,
    costs: CostModel | None = None,
    init_cash: float = config.DEFAULT_INIT_CASH,
    risk_free_rate: float = config.DEFAULT_RISK_FREE_RATE,
    min_trades: int = config.MIN_TRADES_FOR_CONFIDENCE,
    verify_causality: bool = True,
    allow_unadjusted: bool = False,
) -> BacktestResult:
    """Run an honest long-only backtest of ``strategy`` on ``df``.

    ``df`` must carry provenance attrs (provider, timeframe,
    periods_per_year, adjustment) — normally set by the data layer. Stock
    data that is not split/dividend-adjusted is refused unless
    ``allow_unadjusted=True`` is passed explicitly.
    """
    import vectorbt as vbt

    validate_ohlcv(df)
    attrs = df.attrs
    for key in ("periods_per_year", "timeframe", "adjustment"):
        if key not in attrs:
            raise DataIntegrityError(
                f"Data is missing required provenance attr {key!r}. Use the "
                "data layer (or attach provenance explicitly); the engine "
                "will not guess."
            )
    if attrs.get("asset_class") == "stock" and attrs["adjustment"] not in (
        ACCEPTED_ADJUSTMENTS_STOCK
    ):
        if not allow_unadjusted:
            raise UnadjustedDataError(
                f"Stock data adjustment is {attrs['adjustment']!r}, not "
                "split/dividend-adjusted. Unadjusted prices inject fake gaps "
                "at every corporate action. Pass allow_unadjusted=True only "
                "if you truly mean it."
            )
    periods_per_year = float(attrs["periods_per_year"])
    tf_sec = timeframe_to_seconds(attrs["timeframe"])

    costs = costs if costs is not None else CostModel()

    if verify_causality:
        check_causality(
            lambda d: strategy.generate_signals(d).entries, df,
            name=f"{strategy.describe()} entries",
        )
        check_causality(
            lambda d: strategy.generate_signals(d).exits, df,
            name=f"{strategy.describe()} exits",
        )

    signals = strategy.generate_signals(df)
    signals.validate(df.index)

    # --- THE HONESTY SHIFT: close-of-T decision -> open-of-T+1 fill --------
    entries_exec = _shift_for_execution(signals.entries)
    exits_exec = _shift_for_execution(signals.exits)

    open_, close = df["open"], df["close"]
    slippage = costs.slippage_fractions(df)
    freq = pd.Timedelta(seconds=tf_sec)

    pf_net = vbt.Portfolio.from_signals(
        close=close,
        entries=entries_exec,
        exits=exits_exec,
        price=open_,
        fees=costs.fees,
        slippage=slippage,
        init_cash=init_cash,
        freq=freq,
    )
    # Internal zero-cost baseline for COST ATTRIBUTION ONLY (always labelled
    # gross). This is not a user-facing "backtest" and bypasses no guard:
    # the net result above is the headline.
    pf_gross = vbt.Portfolio.from_signals(
        close=close,
        entries=entries_exec,
        exits=exits_exec,
        price=open_,
        fees=0.0,
        slippage=0.0,
        init_cash=init_cash,
        freq=freq,
    )

    trades = _build_trade_log(pf_net.trades.records, open_, close, init_cash)
    gross_trades = _build_trade_log(pf_gross.trades.records, open_, close, init_cash)

    position_open = _position_open(pf_net)
    net = compute_metrics(
        pf_net.value(), trades, position_open, periods_per_year,
        risk_free_rate, min_trades, label="net",
    )
    net.extras["sum_trade_net"] = float(trades["net_pnl"].sum())
    net.extras["sum_trade_gross"] = float(trades["gross_pnl"].sum())
    gross = compute_metrics(
        pf_gross.value(), gross_trades, _position_open(pf_gross),
        periods_per_year, risk_free_rate, min_trades, label="gross",
    )
    gross.extras["sum_trade_gross"] = float(gross_trades["gross_pnl"].sum())
    gross.extras["sum_trade_net"] = float(gross_trades["net_pnl"].sum())

    provenance = {
        "provider": attrs.get("provider", "UNKNOWN"),
        "symbol": attrs.get("symbol", "UNKNOWN"),
        "timeframe": attrs["timeframe"],
        "asset_class": attrs.get("asset_class", "UNKNOWN"),
        "adjustment": attrs["adjustment"],
        "cache": attrs.get("cache", "n/a"),
        "bars": len(df),
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "periods_per_year": periods_per_year,
    }

    return BacktestResult(
        provenance=provenance,
        strategy=strategy.describe(),
        execution_rule=EXECUTION_RULE,
        cost_model=costs.describe(),
        risk_free_rate=risk_free_rate,
        init_cash=init_cash,
        net=net,
        gross=gross,
        trades=trades,
        equity_net=pf_net.value(),
        equity_gross=pf_gross.value(),
        verdict=_verdict(net),
    )
