"""Command-line interface.

Example (the phase-1 end-to-end target):

    quant backtest --symbol BTC/USDT --timeframe 1d --years 5 \
        --strategy sma_crossover --param fast=20 --param slow=50

Running without costs requires the explicit --unrealistic flag.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

from .data import CcxtProvider, DataUnavailableError
from .engine import CostConfig, run_backtest
from .metrics import DEFAULT_MIN_TRADES, compute_metrics
from .report import render_report
from .strategies import STRATEGY_REGISTRY


def _parse_params(pairs: list[str]) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--param expects key=value, got {pair!r}")
        k, v = pair.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            out[k] = float(v)
    return out


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quant",
        description="Quant backtesting & live analysis tool. ANALYSIS ONLY — never places orders.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="Run a backtest on real historical data")
    bt.add_argument("--symbol", required=True, help="e.g. BTC/USDT")
    bt.add_argument("--timeframe", default="1d")
    bt.add_argument("--years", type=float, default=5.0, help="History length from today")
    bt.add_argument("--exchange", default="binance", help="ccxt exchange id")
    bt.add_argument("--strategy", default="sma_crossover", choices=sorted(STRATEGY_REGISTRY))
    bt.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="Strategy parameter, repeatable (e.g. --param fast=20)")
    bt.add_argument("--fees", type=float, default=0.001, help="Fee per side (0.001 = 0.1%%)")
    bt.add_argument("--slippage-atr-fraction", type=float, default=0.05)
    bt.add_argument("--slippage-floor", type=float, default=0.0005)
    bt.add_argument("--init-cash", type=float, default=10_000.0)
    bt.add_argument("--risk-free-rate", type=float, default=0.0, help="Annual, e.g. 0.04")
    bt.add_argument("--min-trades", type=int, default=DEFAULT_MIN_TRADES)
    bt.add_argument("--unrealistic", action="store_true",
                    help="Explicitly allow a zero-cost backtest (labelled OPTIMISTIC)")
    bt.add_argument("--no-cache", action="store_true", help="Bypass the parquet cache")
    bt.add_argument("--trades", action="store_true", help="Also print the per-trade log")
    return p


def cmd_backtest(args: argparse.Namespace) -> int:
    provider = CcxtProvider(exchange_id=args.exchange)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=args.years * 365.25)

    try:
        fetched = provider.fetch_ohlcv(
            args.symbol, args.timeframe, start, end, use_cache=not args.no_cache
        )
    except DataUnavailableError as exc:
        print("DATA UNAVAILABLE — no metrics were computed and none will be estimated.", file=sys.stderr)
        print(f"Reason: {exc}", file=sys.stderr)
        return 1

    df = fetched.df
    strategy = STRATEGY_REGISTRY[args.strategy](**_parse_params(args.param))
    entries, exits = strategy.generate_signals(df)

    if args.unrealistic:
        costs = CostConfig(fee_rate=args.fees, slippage_atr_fraction=args.slippage_atr_fraction,
                           slippage_floor=args.slippage_floor, unrealistic=True)
    else:
        costs = CostConfig(fee_rate=args.fees, slippage_atr_fraction=args.slippage_atr_fraction,
                           slippage_floor=args.slippage_floor)

    result = run_backtest(df, entries, exits, costs=costs, init_cash=args.init_cash)
    metrics = compute_metrics(
        result.equity_curve, result.trades, result.periods_per_year,
        risk_free_rate=args.risk_free_rate, min_trades=args.min_trades,
    )
    provenance = {
        "provider": df.attrs["provider"],
        "symbol": df.attrs["symbol"],
        "timeframe": df.attrs["timeframe"],
        "adjustment": df.attrs["adjustment"],
        "cache": "HIT" if fetched.cache_hit else "MISS (fetched remote)",
    }
    print(render_report(result, metrics, provenance, strategy.describe()))
    if args.trades:
        import pandas as pd

        with pd.option_context("display.width", 200, "display.max_columns", 50):
            print(result.trades.to_string(index=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    if args.command == "backtest":
        return cmd_backtest(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
