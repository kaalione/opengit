"""The backtest engine.

This module is the guardian of honesty. It takes a strategy's signals (decided on
each bar's CLOSE) and runs them through vectorbt under rules that make an
optimistic result impossible by accident:

* **No look-ahead in execution.** Signals decided on bar T are shifted forward
  one bar and filled at bar T+1's OPEN. Same-bar-close fills can never happen —
  the engine refuses to fill at the bar that produced the signal. The
  ``fill_price_basis`` on the result is always ``"next_bar_open"``.
* **Costs ON by default.** Fees (per side) and volatility-aware slippage are
  applied unless an explicit "unrealistic" config is passed.
* **Slippage always hurts** (guaranteed by the cost model + vectorbt's adverse
  slippage convention).
* **Per-trade cost attribution** reconciles exactly: GROSS = NET + FEES +
  SLIPPAGE for every trade, so the dashboard can never show numbers that don't
  add up.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import vectorbt as vbt

from quantlab.config import CostConfig
from quantlab.engine.costs import compute_slippage_fraction
from quantlab.strategies.base import Signals, Strategy

#: The ONLY supported fill basis. Recorded on every result so downstream code
#: (and reviewers) can verify no same-bar-close execution ever occurred.
FILL_PRICE_BASIS = "next_bar_open"


@dataclass
class BacktestResult:
    """Everything a report or dashboard needs — already computed, never re-derived
    by the frontend."""

    symbol: str
    timeframe: str
    strategy_name: str
    strategy_params: dict
    periods_per_year: float
    cost: CostConfig
    fill_price_basis: str

    portfolio: vbt.Portfolio
    returns: pd.Series          # per-bar NET returns
    trades: pd.DataFrame        # per-trade gross/fees/slippage/net attribution
    in_market: pd.Series        # bool position mask (for exposure)
    exec_entries: pd.Series     # signals AFTER the next-bar shift (for inspection/tests)
    exec_exits: pd.Series
    fill_price: pd.Series       # the open series used for fills

    # Totals (the dashboard's headline cost attribution).
    gross_pnl: float = field(default=0.0)
    total_fees: float = field(default=0.0)
    total_slippage: float = field(default=0.0)
    net_pnl: float = field(default=0.0)

    @property
    def n_trades(self) -> int:
        return int(len(self.trades))


def run_backtest(
    df: pd.DataFrame,
    strategy: Strategy,
    *,
    symbol: str,
    timeframe: str,
    periods_per_year: float,
    cost: CostConfig | None = None,
    init_cash: float = 10_000.0,
    atr_window: int = 14,
) -> BacktestResult:
    """Run ``strategy`` on ``df`` under the anti-cheating rules.

    Args:
        df: OHLCV frame (UTC index, columns open/high/low/close/volume).
        strategy: Produces close-decided signals.
        symbol, timeframe: Provenance for the report.
        periods_per_year: Annualization factor from the data provider — never a
            constant.
        cost: Cost configuration. Defaults to realistic costs ON.
        init_cash: Starting capital.
        atr_window: Window for the ATR that drives slippage.
    """
    cost = cost or CostConfig()
    cost.validate()

    if "open" not in df or "close" not in df:
        raise ValueError("df must contain at least 'open' and 'close' columns")

    signals = strategy.generate_signals(df)
    _validate_signals_alignment(signals, df)

    # --- ANTI-CHEAT RULE 1: decide on close[T], fill on open[T+1] -----------
    # Shift signals forward exactly one bar. A signal produced from bar T's close
    # becomes actionable at T+1, and is filled at T+1's OPEN. The bar that
    # produced the signal can never be the bar that fills it.
    exec_entries = signals.entries.shift(1, fill_value=False).astype(bool)
    exec_exits = signals.exits.shift(1, fill_value=False).astype(bool)
    fill_price = df["open"]  # never close — that would be same-bar look-ahead

    # --- costs --------------------------------------------------------------
    if cost.allow_zero_cost and cost.fee_per_side == 0 and cost.slippage_floor == 0 and cost.slippage_atr_mult == 0:
        fees = 0.0
        slippage = 0.0
    else:
        fees = cost.fee_per_side
        slippage = compute_slippage_fraction(df, cost, atr_window=atr_window).to_numpy()

    freq = pd.infer_freq(df.index)

    portfolio = vbt.Portfolio.from_signals(
        close=df["close"],
        entries=exec_entries,
        exits=exec_exits,
        price=fill_price,          # fills at the OPEN
        fees=fees,
        slippage=slippage,         # array: volatility-aware, always adverse
        init_cash=init_cash,
        freq=freq,
    )

    trades = _attribute_costs(portfolio, df)
    in_market = _position_mask(exec_entries, exec_exits)
    returns = portfolio.returns()

    result = BacktestResult(
        symbol=symbol,
        timeframe=timeframe,
        strategy_name=strategy.name,
        strategy_params=strategy.params(),
        periods_per_year=periods_per_year,
        cost=cost,
        fill_price_basis=FILL_PRICE_BASIS,
        portfolio=portfolio,
        returns=returns,
        trades=trades,
        in_market=in_market,
        exec_entries=exec_entries,
        exec_exits=exec_exits,
        fill_price=fill_price,
        gross_pnl=float(trades["gross_pnl"].sum()) if len(trades) else 0.0,
        total_fees=float(trades["fees"].sum()) if len(trades) else 0.0,
        total_slippage=float(trades["slippage"].sum()) if len(trades) else 0.0,
        net_pnl=float(trades["net_pnl"].sum()) if len(trades) else 0.0,
    )
    return result


def _validate_signals_alignment(signals: Signals, df: pd.DataFrame) -> None:
    if not signals.entries.index.equals(df.index):
        raise ValueError("strategy signals must be indexed identically to the OHLCV frame")


def _attribute_costs(portfolio: vbt.Portfolio, df: pd.DataFrame) -> pd.DataFrame:
    """Split every trade into GROSS / FEES / SLIPPAGE / NET that reconcile exactly.

    GROSS is computed from the *clean* fill prices (the bar opens, with no
    slippage). NET and FEES come straight from vectorbt. SLIPPAGE is the residual
    ``GROSS - FEES - NET``, which means the four numbers always add up — the
    dashboard can never display an inconsistent breakdown.
    """
    recs = portfolio.trades.records_readable
    if len(recs) == 0:
        return pd.DataFrame(
            columns=[
                "entry_time", "exit_time", "direction", "size",
                "entry_price", "exit_price", "gross_pnl", "fees", "slippage", "net_pnl",
            ]
        )

    open_px = df["open"]
    rows = []
    for _, r in recs.iterrows():
        entry_t = r["Entry Timestamp"]
        exit_t = r["Exit Timestamp"]
        size = float(r["Size"])
        direction = str(r["Direction"])
        net = float(r["PnL"])
        fees = float(r["Entry Fees"]) + float(r["Exit Fees"])

        clean_entry = float(open_px.loc[entry_t])
        clean_exit = float(open_px.loc[exit_t])
        sign = 1.0 if direction.lower().startswith("long") else -1.0
        gross = sign * (clean_exit - clean_entry) * size
        slippage = gross - fees - net  # residual; guarantees reconciliation

        rows.append(
            {
                "entry_time": entry_t,
                "exit_time": exit_t,
                "direction": direction,
                "size": size,
                "entry_price": float(r["Avg Entry Price"]),
                "exit_price": float(r["Avg Exit Price"]),
                "gross_pnl": gross,
                "fees": fees,
                "slippage": slippage,
                "net_pnl": net,
            }
        )
    return pd.DataFrame(rows)


def _position_mask(exec_entries: pd.Series, exec_exits: pd.Series) -> pd.Series:
    """Reconstruct a long/flat position mask for exposure (matches vbt long-only)."""
    state = 0
    out = np.empty(len(exec_entries), dtype=bool)
    e = exec_entries.to_numpy()
    x = exec_exits.to_numpy()
    for i in range(len(e)):
        if state == 0 and e[i]:
            state = 1
        elif state == 1 and x[i]:
            state = 0
        out[i] = state == 1
    return pd.Series(out, index=exec_entries.index)
