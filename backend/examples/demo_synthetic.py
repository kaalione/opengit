"""End-to-end pipeline demo on SYNTHETIC data.

IMPORTANT: the prices here are SYNTHETIC (a seeded random walk), NOT real market
data. This script exists only to demonstrate that the full pipeline —
signals -> next-bar-open execution -> realistic costs -> cost attribution ->
metrics -> report — runs and reconciles. The numbers are NOT a result about any
real asset and must never be read as one.

To run the real BTC/USDT example from the build order, use:

    quantlab backtest --symbol BTC/USDT --timeframe 1d --years 5 --strategy sma

which fetches real Binance data via ccxt (requires network egress to
api.binance.com).
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly: add the repo's `tests` dir importer + package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantlab.config import CostConfig, ReportConfig
from quantlab.engine.backtest import run_backtest
from quantlab.metrics.core import compute_metrics
from quantlab.reporting.report import format_report
from quantlab.strategies.sma_crossover import SmaCrossover
from tests.conftest import make_ohlcv


def main() -> None:
    print("*" * 72)
    print("  SYNTHETIC DATA DEMO — these prices are NOT real. Pipeline check only.")
    print("*" * 72)

    df = make_ohlcv(n=1500, seed=42)  # ~4 years of synthetic daily bars
    strategy = SmaCrossover(fast=20, slow=50)
    result = run_backtest(
        df,
        strategy,
        symbol="SYN/USDT (SYNTHETIC)",
        timeframe="1d",
        periods_per_year=365,  # treat as 24/7 crypto for the demo
        cost=CostConfig(),     # realistic costs ON by default
    )
    metrics = compute_metrics(result, ReportConfig())
    print(format_report(result, metrics))


if __name__ == "__main__":
    main()
