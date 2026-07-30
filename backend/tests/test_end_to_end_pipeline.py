"""Full-pipeline integration test on SYNTHETIC data.

This proves strategy -> engine -> metrics -> report runs end to end and that
the report states every assumption. Synthetic data is used because tests must
be deterministic and offline; it is never presented as real market results —
the real-data path is exercised by the CLI against binance.
"""

from __future__ import annotations

import pytest

from quant_tool.engine import CostConfig, run_backtest
from quant_tool.metrics import compute_metrics
from quant_tool.report import DISCLAIMER, render_report
from quant_tool.strategies import SmaCrossover

from conftest import make_ohlcv


def test_full_pipeline_sma_crossover_synthetic():
    df = make_ohlcv(n=1500, seed=99)
    strategy = SmaCrossover(fast=20, slow=50)

    entries, exits = strategy.generate_signals(df)
    assert entries.sum() > 0, "synthetic series must produce some crossovers"

    result = run_backtest(df, entries, exits, costs=CostConfig(), init_cash=10_000)
    metrics = compute_metrics(
        result.equity_curve, result.trades, result.periods_per_year, risk_free_rate=0.0
    )

    assert metrics.trade_count > 0
    assert result.total_fees > 0
    assert result.total_slippage > 0

    report = render_report(
        result,
        metrics,
        provenance={
            "provider": "synthetic (test only)",
            "symbol": "SYNTH",
            "timeframe": "1d",
            "adjustment": "not_applicable_crypto",
            "cache": "n/a",
        },
        strategy_desc=strategy.describe(),
    )
    # Every assumption must be stated on the report, and the disclaimer visible.
    for required in (
        "Risk-free rate",
        "Annualization",
        "signal on bar close -> fill at NEXT bar open",
        "GROSS P&L",
        "Fees paid",
        "Slippage cost",
        "NET P&L",
        "Closed trades",
        DISCLAIMER.splitlines()[0],
    ):
        assert required in report, f"report missing: {required!r}"


def test_pipeline_flags_low_sample_size_in_report():
    df = make_ohlcv(n=260, seed=2)  # short history -> few crossovers
    strategy = SmaCrossover(fast=20, slow=50)
    entries, exits = strategy.generate_signals(df)
    result = run_backtest(df, entries, exits, costs=CostConfig())
    metrics = compute_metrics(result.equity_curve, result.trades, result.periods_per_year)
    if metrics.trade_count < metrics.min_trades:
        assert "N too small to trust" in metrics.sample_verdict
    else:  # pragma: no cover - guard if synthetic data changes
        pytest.skip("synthetic data produced >= 30 trades; adjust seed")
