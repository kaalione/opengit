"""Live advisory: CURRENT signal state per strategy — never a recommendation.

The contract with the user: a signal is never shown naked. The dashboard
pairs every signal state with (a) the backtested OOS edge for that setup and
(b) the live-vs-backtest gap so far. This module produces (the state); the
server assembles the rest. Wording is deliberately descriptive
("state: ..."), never imperative ("buy/sell").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import roc, rsi, sma
from ..strategies.base import Strategy
from ..strategies.momentum import MomentumStrategy
from ..strategies.rsi_mean_reversion import RsiMeanReversionStrategy
from ..strategies.sma_crossover import SmaCrossoverStrategy


@dataclass(frozen=True)
class SignalState:
    """Descriptive state of one strategy on the latest CLOSED bar."""

    strategy: str
    state: str  # 'long' | 'flat'
    since: str | None  # timestamp of the signal that set the state
    as_of_bar: str  # last closed bar the state is based on
    detail: str  # human-readable indicator readout

    def sentence(self) -> str:
        since = f" since {self.since}" if self.since else ""
        return (
            f"{self.strategy}: state {self.state.upper()}{since} — {self.detail} "
            f"(as of closed bar {self.as_of_bar}). This is a state readout, "
            "not a recommendation."
        )


def _explain(strategy: Strategy, df: pd.DataFrame) -> str:
    """Indicator readout on the last closed bar, per strategy type."""
    close = df["close"]
    if isinstance(strategy, SmaCrossoverStrategy):
        f = sma(close, strategy.fast).iloc[-1]
        s = sma(close, strategy.slow).iloc[-1]
        if np.isnan(f) or np.isnan(s):
            return "SMA warm-up incomplete — not enough bars yet"
        rel = "above" if f > s else "below"
        return (
            f"SMA({strategy.fast}) {f:.2f} is {rel} SMA({strategy.slow}) {s:.2f}"
        )
    if isinstance(strategy, RsiMeanReversionStrategy):
        r = rsi(close, strategy.period).iloc[-1]
        if np.isnan(r):
            return "RSI warm-up incomplete — not enough bars yet"
        return (
            f"RSI({strategy.period}) is {r:.1f}; entry needs < "
            f"{strategy.oversold:g}, exit needs > {strategy.exit_level:g}"
        )
    if isinstance(strategy, MomentumStrategy):
        m = roc(close, strategy.lookback).iloc[-1]
        if np.isnan(m):
            return "momentum warm-up incomplete — not enough bars yet"
        return (
            f"ROC({strategy.lookback}) is {m:+.2%}; entry needs > "
            f"{strategy.entry_threshold:+.2%}, exit below "
            f"{strategy.exit_threshold:+.2%}"
        )
    return f"params {strategy.params}"


def signal_state(strategy: Strategy, df: pd.DataFrame) -> SignalState:
    """Current position state implied by the strategy's signals on ``df``.

    Reconstructed by replaying entries/exits in order (long-only): the most
    recent effective event decides the state. Uses only CLOSED bars — the
    data layer already guarantees the forming candle is dropped.
    """
    signals = strategy.generate_signals(df)
    state = "flat"
    since: pd.Timestamp | None = None
    entries = signals.entries.to_numpy()
    exits = signals.exits.to_numpy()
    for i in range(len(df)):
        if state == "flat" and entries[i] and not exits[i]:
            state, since = "long", df.index[i]
        elif state == "long" and exits[i]:
            state, since = "flat", df.index[i]
    return SignalState(
        strategy=strategy.describe(),
        state=state,
        since=str(since) if since is not None else None,
        as_of_bar=str(df.index[-1]),
        detail=_explain(strategy, df),
    )
