"""Live trade log, live-vs-backtest comparison, advisory signal state."""

from __future__ import annotations

import pandas as pd
import pytest

from quantskeptic.engine.costs import CostModel
from quantskeptic.live import (
    LiveTrade,
    TradeLog,
    compare_live_vs_model,
    signal_state,
)
from quantskeptic.strategies import RsiMeanReversionStrategy, SmaCrossoverStrategy

from conftest import make_ohlcv


def _trade(**kw) -> LiveTrade:
    base = dict(
        timestamp="2020-06-01T12:00:00+00:00",
        symbol="TEST/SYN",
        side="buy",
        size=1.0,
        intended_price=100.0,
        fill_price=100.2,
        fees=0.1,
    )
    base.update(kw)
    return LiveTrade(**base)


# --- Trade log ----------------------------------------------------------------

def test_log_append_and_read_roundtrip(tmp_path):
    log = TradeLog(tmp_path / "trades.jsonl")
    t1 = _trade()
    t2 = _trade(side="sell", fill_price=99.9, timestamp="2020-06-02T12:00:00+00:00")
    log.append(t1)
    log.append(t2)
    assert log.read_all() == [t1, t2]


def test_corrupt_line_reported_not_skipped(tmp_path):
    path = tmp_path / "trades.jsonl"
    path.write_text('{"broken": true}\n')
    with pytest.raises(ValueError, match="Corrupt trade-log line 1"):
        TradeLog(path).read_all()


def test_validation_refuses_nonsense():
    with pytest.raises(ValueError):
        _trade(side="hold")
    with pytest.raises(ValueError):
        _trade(size=-1)
    with pytest.raises(ValueError):
        _trade(timestamp="2020-06-01T12:00:00")  # naive timestamp


def test_realized_slippage_signs():
    # Buy above intent = cost (positive). Sell below intent = cost.
    assert _trade(side="buy", fill_price=100.2).realized_slippage_fraction > 0
    assert _trade(side="buy", fill_price=99.8).realized_slippage_fraction < 0
    assert _trade(side="sell", fill_price=99.8).realized_slippage_fraction > 0
    assert _trade(side="sell", fill_price=100.2).realized_slippage_fraction < 0


# --- Comparison -----------------------------------------------------------------

def _market():
    df = make_ohlcv(n=300, seed=5, start="2020-01-01")
    return {"TEST/SYN": df}


def test_comparison_computes_gaps():
    market = _market()
    costs = CostModel()
    trades = [_trade(), _trade(side="sell", fill_price=99.5)]
    cmp_ = compare_live_vs_model(trades, market, costs)
    assert cmp_.n_trades == 2 and cmp_.n_with_model == 2
    for c in cmp_.per_trade:
        assert c.modeled_slippage is not None and c.modeled_slippage > 0
        assert c.slippage_gap == pytest.approx(
            c.trade.realized_slippage_fraction - c.modeled_slippage
        )
        assert c.fee_gap == pytest.approx(
            c.trade.realized_fee_fraction - costs.fees
        )


def test_trades_without_market_data_excluded_and_reported():
    trades = [_trade(symbol="UNKNOWN/PAIR")]
    cmp_ = compare_live_vs_model(trades, {}, CostModel())
    assert cmp_.n_with_model == 0
    assert cmp_.n_excluded_no_data == 1
    assert cmp_.mean_slippage_gap is None  # not guessed
    assert any("excluded" in line for line in cmp_.describe())


def test_suggestion_when_reality_consistently_worse():
    """Realized slippage far above the model on every trade must trigger
    the raise-the-model suggestion."""
    market = _market()
    trades = [
        _trade(fill_price=102.0, timestamp=f"2020-06-{d:02d}T12:00:00+00:00")
        for d in range(1, 11)
    ]  # 2% realized slippage each — far above the ATR model
    cmp_ = compare_live_vs_model(trades, market, CostModel())
    assert cmp_.share_exceeding_model == 1.0
    assert cmp_.suggestion is not None
    assert "MODEL TOO KIND" in cmp_.suggestion


def test_no_suggestion_when_model_is_conservative_enough():
    market = _market()
    trades = [
        _trade(fill_price=100.0001, timestamp=f"2020-06-{d:02d}T12:00:00+00:00")
        for d in range(1, 11)
    ]  # ~0 realized slippage, model assumes more
    cmp_ = compare_live_vs_model(trades, market, CostModel())
    assert cmp_.suggestion is None


# --- Advisory -------------------------------------------------------------------

def test_signal_state_reflects_last_signal(ohlcv):
    strat = SmaCrossoverStrategy(fast=10, slow=30)
    state = signal_state(strat, ohlcv)
    assert state.state in ("long", "flat")
    assert state.as_of_bar == str(ohlcv.index[-1])
    # Replaying signals manually must give the same state.
    sig = strat.generate_signals(ohlcv)
    manual, since = "flat", None
    for i in range(len(ohlcv)):
        if manual == "flat" and sig.entries.iloc[i] and not sig.exits.iloc[i]:
            manual, since = "long", ohlcv.index[i]
        elif manual == "long" and sig.exits.iloc[i]:
            manual, since = "flat", ohlcv.index[i]
    assert state.state == manual


def test_signal_state_never_recommends(ohlcv):
    s = signal_state(RsiMeanReversionStrategy(), ohlcv)
    sentence = s.sentence().lower()
    assert "not a recommendation" in sentence
    for imperative in ("should buy", "should sell", "buy now", "sell now"):
        assert imperative not in sentence


def test_advisory_detail_shows_indicator_readout(ohlcv):
    s = signal_state(RsiMeanReversionStrategy(period=14), ohlcv)
    assert "RSI(14)" in s.detail and "entry needs" in s.detail
