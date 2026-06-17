"""Command-line entry point for running an honest backtest.

Example (the build-order step 2 example):

    quantlab backtest --symbol BTC/USDT --timeframe 1d --years 5 \
        --strategy sma --fast 20 --slow 50

Costs are ON by default. A zero-cost run requires the explicit ``--unrealistic``
flag. The CLI prints only numbers the backend computed — the same code path the
dashboard will use, so they can never diverge.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv

from quantlab.config import CostConfig, ReportConfig
from quantlab.data.base import ProviderError
from quantlab.data.cache import ParquetCache
from quantlab.data.crypto import CcxtProvider
from quantlab.engine.backtest import run_backtest
from quantlab.metrics.core import compute_metrics
from quantlab.reporting.report import format_report
from quantlab.strategies.sma_crossover import SmaCrossover

STRATEGIES = {"sma": SmaCrossover}


def _build_strategy(args):
    if args.strategy == "sma":
        return SmaCrossover(fast=args.fast, slow=args.slow)
    raise SystemExit(
        f"Unknown strategy {args.strategy!r}. Available now: {sorted(STRATEGIES)} "
        "(RSI mean-reversion and momentum are on the post-review list)."
    )


def cmd_backtest(args) -> int:
    load_dotenv()

    provider = CcxtProvider(exchange_id=args.exchange, timeframe=args.timeframe)
    cache = ParquetCache()
    start = datetime.now(timezone.utc) - timedelta(days=int(args.years * 365.25))

    cached = None if args.no_cache else cache.get(provider.name, args.symbol, args.timeframe)
    if cached is not None:
        df = cached
        print(f"[data] {cache.stats}  (using cached {args.symbol} {args.timeframe})")
    else:
        print(
            f"[data] fetching {args.symbol} {args.timeframe} from {provider.name} "
            f"since {start.date()} ..."
        )
        try:
            df = provider.fetch_ohlcv(args.symbol, args.timeframe, start=start)
        except ProviderError as exc:
            # Missing data is reported explicitly — never guessed or filled in.
            print(f"\nERROR: could not fetch real market data.\n  {exc}", file=sys.stderr)
            print(
                "\nThis tool refuses to fabricate or estimate prices. Fix the data "
                "source (network access / API key / symbol) and retry.",
                file=sys.stderr,
            )
            return 2
        cache.put(provider.name, args.symbol, args.timeframe, df)
        print(f"[data] {cache.stats}  fetched {len(df)} bars")

    cost = CostConfig(
        fee_per_side=0.0 if args.unrealistic else args.fees,
        slippage_atr_mult=0.0 if args.unrealistic else args.slippage_atr_mult,
        slippage_floor=0.0 if args.unrealistic else args.slippage_floor,
        allow_zero_cost=args.unrealistic,
    )
    if args.unrealistic:
        print("\n*** WARNING: --unrealistic set — costs OFF. Results are FANTASY. ***\n")

    strategy = _build_strategy(args)
    result = run_backtest(
        df,
        strategy,
        symbol=args.symbol,
        timeframe=args.timeframe,
        periods_per_year=provider.periods_per_year,
        cost=cost,
        init_cash=args.init_cash,
    )
    metrics = compute_metrics(result, ReportConfig(risk_free_rate_annual=args.risk_free))
    print()
    print(format_report(result, metrics))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="quantlab", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="run a single backtest and print real metrics")
    bt.add_argument("--symbol", default="BTC/USDT")
    bt.add_argument("--timeframe", default="1d")
    bt.add_argument("--years", type=float, default=5.0)
    bt.add_argument("--exchange", default="binance")
    bt.add_argument("--strategy", default="sma", choices=sorted(STRATEGIES))
    bt.add_argument("--fast", type=int, default=20)
    bt.add_argument("--slow", type=int, default=50)
    bt.add_argument("--init-cash", type=float, default=10_000.0, dest="init_cash")
    bt.add_argument("--fees", type=float, default=0.001, help="fee per side (default 0.1%%)")
    bt.add_argument("--slippage-atr-mult", type=float, default=1.0, dest="slippage_atr_mult")
    bt.add_argument("--slippage-floor", type=float, default=0.0005, dest="slippage_floor")
    bt.add_argument("--risk-free", type=float, default=0.0, dest="risk_free",
                    help="annual risk-free rate (default 0%%, stated on report)")
    bt.add_argument("--unrealistic", action="store_true",
                    help="DISABLE costs (fantasy mode) — required to run zero-cost")
    bt.add_argument("--no-cache", action="store_true", dest="no_cache")
    bt.set_defaults(func=cmd_backtest)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
