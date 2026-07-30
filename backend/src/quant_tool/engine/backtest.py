"""The honest backtest engine (vectorbt wrapper).

Anti-cheating rules ENFORCED here, not configurable:

1. **No same-bar-close execution.** Signals are evaluated on bar T's CLOSE;
   the engine shifts them one bar and fills at bar T+1's OPEN. There is no
   parameter to change this. A signal on the final bar never fills (its
   next open does not exist yet).
2. **Costs on by default.** The engine only accepts a :class:`CostConfig`,
   whose constructor refuses zero costs without ``unrealistic=True``.
3. **Slippage always adverse** and volatility-aware (fraction of prior-bar
   ATR with a floor) — see ``slippage.py``.
4. **Per-trade cost attribution.** Every trade in the log carries gross P&L,
   fees, slippage cost, and net P&L separately, and the engine asserts the
   identity ``net == gross - fees - slippage`` so costs can never silently
   leak out of the accounting.

For stocks, the engine additionally refuses unadjusted price data unless
``allow_unadjusted=True`` is passed explicitly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import vectorbt as vbt

from ..data.base import ADJ_UNADJUSTED, validate_ohlcv
from .costs import CostConfig
from .slippage import slippage_fractions

logger = logging.getLogger(__name__)

TRADE_LOG_COLUMNS = [
    "entry_time", "exit_time", "size", "raw_entry_price", "fill_entry_price",
    "raw_exit_price", "fill_exit_price", "gross_pnl", "fees", "slippage_cost",
    "net_pnl", "status",
]


@dataclass
class BacktestResult:
    """Everything downstream consumers (report/CLI/dashboard) may display.

    The frontend never recomputes any of this — these numbers are the single
    source of truth.
    """

    equity_curve: pd.Series          # net-of-costs portfolio value per bar
    trades: pd.DataFrame             # per-trade log incl. gross/fees/slippage/net
    positions: pd.Series             # position size per bar (for exposure)
    init_cash: float
    costs: CostConfig
    periods_per_year: float
    total_fees: float = field(init=False)
    total_slippage: float = field(init=False)

    def __post_init__(self) -> None:
        closed = self.trades
        self.total_fees = float(closed["fees"].sum()) if len(closed) else 0.0
        self.total_slippage = float(closed["slippage_cost"].sum()) if len(closed) else 0.0


def run_backtest(
    ohlcv: pd.DataFrame,
    entries: pd.Series,
    exits: pd.Series,
    costs: CostConfig | None = None,
    init_cash: float = 10_000.0,
    periods_per_year: float | None = None,
    allow_unadjusted: bool = False,
) -> BacktestResult:
    """Run a long-only backtest with enforced next-bar-open execution.

    Args:
        ohlcv: validated OHLCV frame (see data layer). ``attrs`` provenance is
            used for the adjusted-price check and annualization when present.
        entries/exits: boolean signals evaluated on bar CLOSES (the strategy
            contract). The engine performs the +1 bar shift itself.
        costs: cost model; defaults to realistic ``CostConfig()``.
        init_cash: starting cash.
        periods_per_year: annualization factor; taken from ``ohlcv.attrs`` if
            omitted. Required one way or the other — there is no silent
            default, because a wrong factor corrupts every ratio.
        allow_unadjusted: explicit override to backtest stock data that is not
            split/dividend adjusted. Off by default on purpose.
    """
    validate_ohlcv(ohlcv)
    costs = costs if costs is not None else CostConfig()

    adjustment = ohlcv.attrs.get("adjustment")
    if adjustment == ADJ_UNADJUSTED and not allow_unadjusted:
        raise ValueError(
            "Refusing to backtest UNADJUSTED stock prices: corporate actions "
            "inject fake gaps that corrupt every return. Use split/dividend-"
            "adjusted data, or pass allow_unadjusted=True if you accept that."
        )

    if periods_per_year is None:
        periods_per_year = ohlcv.attrs.get("periods_per_year")
    if periods_per_year is None:
        raise ValueError(
            "periods_per_year is required (from provider attrs or explicitly). "
            "Annualization is never a silent global constant."
        )

    entries = entries.reindex(ohlcv.index, fill_value=False).astype(bool)
    exits = exits.reindex(ohlcv.index, fill_value=False).astype(bool)

    # ANTI-CHEATING RULE 1 (not configurable): a signal on bar T's close is
    # executable no earlier than bar T+1's open. The shift below IS that rule;
    # `price=open` makes the fill land on the open. tests/test_execution_timing.py
    # proves a same-bar-close fill cannot occur.
    entries_exec = entries.shift(1, fill_value=False)
    exits_exec = exits.shift(1, fill_value=False)

    slip = slippage_fractions(ohlcv, costs)

    pf = vbt.Portfolio.from_signals(
        close=ohlcv["close"],
        entries=entries_exec,
        exits=exits_exec,
        price=ohlcv["open"],
        fees=costs.fee_rate,
        slippage=slip.values,
        init_cash=init_cash,
        direction="longonly",
    )

    trades = _build_trade_log(pf, ohlcv)
    _assert_accounting_identity(trades)

    return BacktestResult(
        equity_curve=pf.value(),
        trades=trades,
        positions=pf.asset_flow().cumsum(),
        init_cash=init_cash,
        costs=costs,
        periods_per_year=float(periods_per_year),
    )


def _build_trade_log(pf: "vbt.Portfolio", ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Per-trade cost attribution: gross P&L, fees, slippage, net — separately.

    Raw prices are the bar OPENs the engine targeted; fill prices are what
    vectorbt recorded after adverse slippage. The gap between them, times
    size, is the slippage cost. Open (unclosed) trades are valued at the
    last close with no exit costs and flagged ``status='open'``.
    """
    rec = pf.trades.records
    open_px = ohlcv["open"].to_numpy()
    last_close = float(ohlcv["close"].iloc[-1])
    rows = []
    for r in rec.itertuples(index=False):
        is_closed = int(r.status) == 1
        raw_entry = float(open_px[int(r.entry_idx)])
        entry_slip = (float(r.entry_price) - raw_entry) * float(r.size)
        if is_closed:
            raw_exit = float(open_px[int(r.exit_idx)])
            exit_slip = (raw_exit - float(r.exit_price)) * float(r.size)
        else:
            raw_exit = last_close  # mark-to-market; no exit executed yet
            exit_slip = 0.0
        gross = (raw_exit - raw_entry) * float(r.size)
        fees = float(r.entry_fees) + float(r.exit_fees)
        slip_cost = entry_slip + exit_slip
        rows.append({
            "entry_time": ohlcv.index[int(r.entry_idx)],
            "exit_time": ohlcv.index[int(r.exit_idx)] if is_closed else pd.NaT,
            "size": float(r.size),
            "raw_entry_price": raw_entry,
            "fill_entry_price": float(r.entry_price),
            "raw_exit_price": raw_exit,
            "fill_exit_price": float(r.exit_price) if is_closed else np.nan,
            "gross_pnl": gross,
            "fees": fees,
            "slippage_cost": slip_cost,
            "net_pnl": float(r.pnl),
            "status": "closed" if is_closed else "open",
        })
    return pd.DataFrame(rows, columns=TRADE_LOG_COLUMNS)


def _assert_accounting_identity(trades: pd.DataFrame) -> None:
    """net == gross - fees - slippage, per closed trade. Costs cannot vanish."""
    closed = trades[trades["status"] == "closed"]
    if closed.empty:
        return
    recon = closed["gross_pnl"] - closed["fees"] - closed["slippage_cost"]
    if not np.allclose(recon, closed["net_pnl"], rtol=1e-8, atol=1e-6):
        raise AssertionError(
            "Trade accounting identity violated (net != gross - fees - slippage). "
            "Refusing to report numbers that don't reconcile."
        )
