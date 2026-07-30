"""Command-line entry point for honest backtesting & validation.

Subcommands:
    backtest     one backtest, real metrics, cost attribution (build-order step 2)
    walkforward  IS/OOS optimization + deflated Sharpe (overfitting defense)
    montecarlo   sequence-preserving block bootstrap robustness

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
from quantlab.strategies import STRATEGIES
from quantlab.validation.trials import TrialRegistry
from quantlab.validation.walk_forward import DEFAULT_GRIDS, run_walk_forward
from quantlab.montecarlo.bootstrap import run_monte_carlo_block, run_monte_carlo_iid_trades


def _build_strategy(args):
    cls = STRATEGIES[args.strategy]
    if args.strategy == "sma":
        return cls(fast=args.fast, slow=args.slow)
    return cls()  # rsi / momentum use their defaults on the plain backtest path


def _cost_from_args(args) -> CostConfig:
    if args.unrealistic:
        print("\n*** WARNING: --unrealistic set — costs OFF. Results are FANTASY. ***\n")
        return CostConfig(fee_per_side=0.0, slippage_atr_mult=0.0, slippage_floor=0.0, allow_zero_cost=True)
    return CostConfig(
        fee_per_side=args.fees,
        slippage_atr_mult=args.slippage_atr_mult,
        slippage_floor=args.slippage_floor,
    )


def _load_data(args, provider: CcxtProvider):
    """Fetch (or load cached) OHLCV. Reports failure explicitly — never guesses."""
    cache = ParquetCache()
    start = datetime.now(timezone.utc) - timedelta(days=int(args.years * 365.25))
    cached = None if args.no_cache else cache.get(provider.name, args.symbol, args.timeframe)
    if cached is not None:
        print(f"[data] {cache.stats}  (using cached {args.symbol} {args.timeframe})")
        return cached
    print(f"[data] fetching {args.symbol} {args.timeframe} from {provider.name} since {start.date()} ...")
    try:
        df = provider.fetch_ohlcv(args.symbol, args.timeframe, start=start)
    except ProviderError as exc:
        print(f"\nERROR: could not fetch real market data.\n  {exc}", file=sys.stderr)
        print(
            "\nThis tool refuses to fabricate or estimate prices. Fix the data "
            "source (network access / API key / symbol) and retry.",
            file=sys.stderr,
        )
        raise SystemExit(2)
    cache.put(provider.name, args.symbol, args.timeframe, df)
    print(f"[data] {cache.stats}  fetched {len(df)} bars")
    return df


def cmd_backtest(args) -> int:
    load_dotenv()
    provider = CcxtProvider(exchange_id=args.exchange, timeframe=args.timeframe)
    df = _load_data(args, provider)
    cost = _cost_from_args(args)
    result = run_backtest(
        df, _build_strategy(args), symbol=args.symbol, timeframe=args.timeframe,
        periods_per_year=provider.periods_per_year, cost=cost, init_cash=args.init_cash,
    )
    metrics = compute_metrics(result, ReportConfig(risk_free_rate_annual=args.risk_free))
    print("\n" + format_report(result, metrics))
    return 0


def cmd_walkforward(args) -> int:
    load_dotenv()
    provider = CcxtProvider(exchange_id=args.exchange, timeframe=args.timeframe)
    df = _load_data(args, provider)
    cost = _cost_from_args(args)
    report = ReportConfig(risk_free_rate_annual=args.risk_free)
    registry = TrialRegistry()
    if args.reset_trials:
        registry.reset(STRATEGIES[args.strategy]().name, args.symbol, args.timeframe)

    grid = DEFAULT_GRIDS[args.strategy]
    wf = run_walk_forward(
        df, STRATEGIES[args.strategy], grid,
        symbol=args.symbol, timeframe=args.timeframe,
        periods_per_year=provider.periods_per_year, cost=cost, report=report,
        oos_fraction=args.oos_fraction, divergence_threshold=args.divergence_threshold,
        in_sample_only=args.in_sample_only, trial_registry=registry, init_cash=args.init_cash,
    )
    headline_metrics = wf.is_metrics if args.in_sample_only else wf.oos_metrics
    print("\n" + format_report(wf.full_result, headline_metrics, walk_forward=wf, deflated=wf.deflated))
    return 0


def cmd_montecarlo(args) -> int:
    load_dotenv()
    provider = CcxtProvider(exchange_id=args.exchange, timeframe=args.timeframe)
    df = _load_data(args, provider)
    cost = _cost_from_args(args)
    strategy = _build_strategy(args)
    result = run_backtest(
        df, strategy, symbol=args.symbol, timeframe=args.timeframe,
        periods_per_year=provider.periods_per_year, cost=cost, init_cash=args.init_cash,
    )
    metrics = compute_metrics(result, ReportConfig(risk_free_rate_annual=args.risk_free))
    print(f"[montecarlo] running {args.runs:,} {args.method} simulations (seed {args.seed}) ...")
    if args.method == "iid":
        mc = run_monte_carlo_iid_trades(result, n_runs=args.runs, seed=args.seed, init_cash=args.init_cash)
    else:
        mc = run_monte_carlo_block(
            df, strategy, symbol=args.symbol, timeframe=args.timeframe,
            periods_per_year=provider.periods_per_year, cost=cost,
            n_runs=args.runs, mean_block=args.mean_block, seed=args.seed, init_cash=args.init_cash,
        )
    print("\n" + format_report(result, metrics, monte_carlo=mc))
    return 0


def _add_common(sp):
    sp.add_argument("--symbol", default="BTC/USDT")
    sp.add_argument("--timeframe", default="1d")
    sp.add_argument("--years", type=float, default=5.0)
    sp.add_argument("--exchange", default="binance")
    sp.add_argument("--strategy", default="sma", choices=sorted(STRATEGIES))
    sp.add_argument("--fast", type=int, default=20)
    sp.add_argument("--slow", type=int, default=50)
    sp.add_argument("--init-cash", type=float, default=10_000.0, dest="init_cash")
    sp.add_argument("--fees", type=float, default=0.001, help="fee per side (default 0.1%%)")
    sp.add_argument("--slippage-atr-mult", type=float, default=1.0, dest="slippage_atr_mult")
    sp.add_argument("--slippage-floor", type=float, default=0.0005, dest="slippage_floor")
    sp.add_argument("--risk-free", type=float, default=0.0, dest="risk_free")
    sp.add_argument("--unrealistic", action="store_true", help="DISABLE costs (fantasy mode)")
    sp.add_argument("--no-cache", action="store_true", dest="no_cache")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="quantlab", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    bt = sub.add_parser("backtest", help="one backtest, real metrics + cost attribution")
    _add_common(bt)
    bt.set_defaults(func=cmd_backtest)

    wf = sub.add_parser("walkforward", help="IS/OOS optimization + deflated Sharpe")
    _add_common(wf)
    wf.add_argument("--oos-fraction", type=float, default=0.3, dest="oos_fraction")
    wf.add_argument("--divergence-threshold", type=float, default=0.5, dest="divergence_threshold")
    wf.add_argument("--in-sample-only", action="store_true", dest="in_sample_only",
                    help="report IS-only (labelled OPTIMISTIC)")
    wf.add_argument("--reset-trials", action="store_true", dest="reset_trials",
                    help="clear the persisted trial count for this strategy/symbol first")
    wf.set_defaults(func=cmd_walkforward)

    mc = sub.add_parser("montecarlo", help="sequence-preserving block bootstrap robustness")
    _add_common(mc)
    mc.add_argument("--runs", type=int, default=10_000)
    mc.add_argument("--method", choices=["block", "iid"], default="block",
                    help="block (honest default) or iid trade-shuffle (OPTIMISTIC)")
    mc.add_argument("--mean-block", type=float, default=10.0, dest="mean_block")
    mc.add_argument("--seed", type=int, default=12345)
    mc.set_defaults(func=cmd_montecarlo)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
