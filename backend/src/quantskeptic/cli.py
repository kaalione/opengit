"""Command-line interface.

Example (the phase-1 reference run):

    uv run quantskeptic backtest --symbol BTC/USDT --timeframe 1d --years 5 \
        --strategy sma --param fast=20 --param slow=50

ANALYSIS ONLY: no command in this CLI places, modifies, or cancels orders.
"""

from __future__ import annotations

from datetime import timezone

import pandas as pd
import typer

from . import config
from .data import CcxtProvider
from .engine import CostModel, render_report, run_backtest
from .errors import QuantSkepticError
from .strategies import STRATEGY_REGISTRY

app = typer.Typer(
    add_completion=False,
    help="quantskeptic — honest backtesting & trading analysis. Never places orders.",
)


@app.callback()
def _root() -> None:
    """quantskeptic: honest backtesting. Analysis only — never places orders."""


def _parse_params(params: list[str]) -> dict:
    out: dict = {}
    for p in params:
        if "=" not in p:
            raise typer.BadParameter(f"--param must be key=value, got {p!r}")
        k, v = p.split("=", 1)
        try:
            out[k] = int(v)
        except ValueError:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


@app.command()
def backtest(
    symbol: str = typer.Option("BTC/USDT", help="Market symbol."),
    timeframe: str = typer.Option("1d", help="Bar size, e.g. 1h, 1d."),
    years: float = typer.Option(5.0, help="Years of history to fetch."),
    strategy: str = typer.Option("sma", help=f"One of: {', '.join(STRATEGY_REGISTRY)}."),
    param: list[str] = typer.Option([], help="Strategy param key=value (repeatable)."),
    exchange: str = typer.Option("binance", help="ccxt exchange id."),
    fees: float = typer.Option(config.DEFAULT_FEES, help="Fee per side (0.001 = 0.1%)."),
    slippage_atr_fraction: float = typer.Option(
        config.DEFAULT_SLIPPAGE_ATR_FRACTION, help="Slippage as fraction of ATR."
    ),
    slippage_floor: float = typer.Option(
        config.DEFAULT_SLIPPAGE_FLOOR, help="Minimum slippage per fill."
    ),
    init_cash: float = typer.Option(config.DEFAULT_INIT_CASH),
    min_trades: int = typer.Option(config.MIN_TRADES_FOR_CONFIDENCE),
    unrealistic: bool = typer.Option(
        False,
        "--unrealistic",
        help="EXPLICIT opt-in to zero/low-cost (optimistic, lying) runs.",
    ),
) -> None:
    """Run one honest backtest and print the full report."""
    if strategy not in STRATEGY_REGISTRY:
        raise typer.BadParameter(
            f"Unknown strategy {strategy!r}; choose from {list(STRATEGY_REGISTRY)}"
        )
    strat = STRATEGY_REGISTRY[strategy](**_parse_params(param))
    costs = CostModel(
        fees=fees,
        slippage_atr_fraction=slippage_atr_fraction,
        slippage_floor=slippage_floor,
        allow_unrealistic=unrealistic,
    )
    provider = CcxtProvider(exchange_id=exchange)
    end = pd.Timestamp.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=round(years * 365.25))
    try:
        df = provider.get_ohlcv(symbol, timeframe, start=start, end=end)
        result = run_backtest(
            df, strat, costs=costs, init_cash=init_cash, min_trades=min_trades
        )
    except QuantSkepticError as exc:
        typer.secho(f"REFUSED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.secho(
        "NOTE: single-split, in-sample result — OPTIMISTIC. Parameters were "
        "not validated out-of-sample; use `quantskeptic walkforward` for the "
        "honest verdict.",
        fg=typer.colors.YELLOW,
    )
    typer.echo(render_report(result))


@app.command()
def walkforward(
    symbol: str = typer.Option("BTC/USDT"),
    timeframe: str = typer.Option("1d"),
    years: float = typer.Option(5.0),
    strategy: str = typer.Option("sma"),
    grid: list[str] = typer.Option(
        [],
        help="Grid entry key=v1,v2,v3 (repeatable). Default grid per strategy "
        "if omitted.",
    ),
    exchange: str = typer.Option("binance"),
    is_fraction: float = typer.Option(0.7, help="In-sample share of history."),
    divergence_threshold: float = typer.Option(
        0.5, help="OOS Sharpe below this fraction of IS Sharpe flags overfit."
    ),
    fees: float = typer.Option(config.DEFAULT_FEES),
    unrealistic: bool = typer.Option(False, "--unrealistic"),
    show_is: bool = typer.Option(
        False,
        "--show-is",
        help="ALSO print the full in-sample report (labelled OPTIMISTIC).",
    ),
) -> None:
    """Walk-forward evaluation: params chosen in-sample, HEADLINE metrics
    out-of-sample, trial counting + deflated Sharpe. The honest default."""
    from .engine.walkforward import walk_forward
    from .strategies import STRATEGY_REGISTRY as REG

    if strategy not in REG:
        raise typer.BadParameter(f"Unknown strategy {strategy!r}")
    if grid:
        param_grid = {}
        for g in grid:
            if "=" not in g:
                raise typer.BadParameter(f"--grid must be key=v1,v2 got {g!r}")
            k, vals = g.split("=", 1)
            parsed = []
            for v in vals.split(","):
                try:
                    parsed.append(int(v))
                except ValueError:
                    parsed.append(float(v))
            param_grid[k] = parsed
    else:
        from .server import DEFAULT_GRIDS

        param_grid = DEFAULT_GRIDS[strategy]

    costs = CostModel(fees=fees, allow_unrealistic=unrealistic)
    provider = CcxtProvider(exchange_id=exchange)
    end = pd.Timestamp.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=round(years * 365.25))
    try:
        df = provider.get_ohlcv(symbol, timeframe, start=start, end=end)
        wf = walk_forward(
            df, REG[strategy], param_grid, costs=costs,
            is_fraction=is_fraction, divergence_threshold=divergence_threshold,
        )
    except QuantSkepticError as exc:
        typer.secho(f"REFUSED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)

    typer.echo("=" * 72)
    typer.echo(f"WALK-FORWARD  {symbol} {timeframe}  strategy={strategy}")
    typer.echo(
        f"IS {wf.is_range[0]} → {wf.is_range[1]}  |  "
        f"OOS {wf.oos_range[0]} → {wf.oos_range[1]}"
    )
    typer.echo(f"Best params (chosen on IS only): {wf.best_params}")
    typer.echo(
        f"Trials: {wf.n_trials_this_run} this run, "
        f"{wf.n_trials_cumulative} cumulative for this strategy/symbol/timeframe"
    )
    for line in wf.verdict:
        typer.echo(f"  {line}")
    typer.echo("=" * 72)
    typer.echo("HEADLINE REPORT — OUT-OF-SAMPLE ONLY:")
    typer.echo(render_report(wf.oos_result))
    if show_is:
        typer.secho(
            "IN-SAMPLE report below — OPTIMISTIC by construction (params were "
            "selected on this very data):",
            fg=typer.colors.YELLOW,
        )
        typer.echo(render_report(wf.is_result))


@app.command()
def montecarlo(
    symbol: str = typer.Option("BTC/USDT"),
    timeframe: str = typer.Option("1d"),
    years: float = typer.Option(5.0),
    strategy: str = typer.Option("sma"),
    param: list[str] = typer.Option([]),
    exchange: str = typer.Option("binance"),
    n_runs: int = typer.Option(10_000),
    seed: int = typer.Option(42, help="RNG seed — logged for reproducibility."),
    method: str = typer.Option(
        "block", help="'block' (default, streak-preserving) or 'iid_trades' "
        "(OPTIMISTIC on drawdown)."
    ),
) -> None:
    """Monte Carlo resampling of a strategy's realized returns."""
    from .engine.montecarlo import block_bootstrap, iid_trade_shuffle

    if strategy not in STRATEGY_REGISTRY:
        raise typer.BadParameter(f"Unknown strategy {strategy!r}")
    strat = STRATEGY_REGISTRY[strategy](**_parse_params(param))
    provider = CcxtProvider(exchange_id=exchange)
    end = pd.Timestamp.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=round(years * 365.25))
    try:
        df = provider.get_ohlcv(symbol, timeframe, start=start, end=end)
        result = run_backtest(df, strat)
        if method == "block":
            mc = block_bootstrap(
                result.equity_net.pct_change().dropna(), n_runs=n_runs, seed=seed
            )
        elif method == "iid_trades":
            closed = result.trades[result.trades["status"] == "closed"]
            mc = iid_trade_shuffle(
                closed["net_pnl"] / result.init_cash, n_runs=n_runs, seed=seed
            )
        else:
            raise typer.BadParameter(f"Unknown method {method!r}")
    except QuantSkepticError as exc:
        typer.secho(f"REFUSED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    except ValueError as exc:
        typer.secho(f"REFUSED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    typer.echo(config.DISCLAIMER)
    for line in mc.describe():
        typer.echo(line)


@app.command("log-trade")
def log_trade(
    symbol: str = typer.Option(...),
    side: str = typer.Option(..., help="'buy' or 'sell' (a trade YOU made)."),
    size: float = typer.Option(...),
    intended: float = typer.Option(..., help="Price at decision time."),
    fill: float = typer.Option(..., help="Actual average fill price."),
    fees: float = typer.Option(..., help="Absolute fees in quote currency."),
    strategy: str = typer.Option(None),
    time: str = typer.Option(None, help="ISO-8601 UTC; default: now."),
    note: str = typer.Option(None),
) -> None:
    """Log a REAL trade you executed manually — the ground truth the
    backtest is later compared against."""
    from datetime import datetime as dt

    from .live import LiveTrade, TradeLog

    ts = time or dt.now(timezone.utc).isoformat()
    try:
        trade = LiveTrade(
            timestamp=ts, symbol=symbol, side=side, size=size,
            intended_price=intended, fill_price=fill, fees=fees,
            strategy=strategy, note=note,
        )
    except ValueError as exc:
        typer.secho(f"REFUSED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    TradeLog().append(trade)
    slip = trade.realized_slippage_fraction
    typer.echo(
        f"Logged. Realized slippage vs intent: {slip:+.4%} "
        f"({'cost' if slip > 0 else 'improvement'}), fee fraction "
        f"{trade.realized_fee_fraction:.4%}."
    )


@app.command("live-report")
def live_report_cmd(
    exchange: str = typer.Option("binance"),
    timeframe: str = typer.Option("1d"),
    years: float = typer.Option(2.0),
) -> None:
    """Compare logged REAL fills vs the backtest's cost model."""
    from .live import TradeLog, compare_live_vs_model

    trades = TradeLog().read_all()
    if not trades:
        typer.echo("No live trades logged yet. Use `quantskeptic log-trade`.")
        raise typer.Exit()
    provider = CcxtProvider(exchange_id=exchange)
    end = pd.Timestamp.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=round(years * 365.25))
    market_data = {}
    for sym in sorted({t.symbol for t in trades}):
        try:
            market_data[sym] = provider.get_ohlcv(sym, timeframe, start, end)
        except QuantSkepticError as exc:
            typer.secho(f"[data] {sym}: {exc}", fg=typer.colors.YELLOW, err=True)
    comparison = compare_live_vs_model(trades, market_data)
    typer.echo(config.DISCLAIMER)
    for line in comparison.describe():
        typer.echo(line)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    """Run the dashboard API server (analysis only — never places orders)."""
    import uvicorn

    uvicorn.run("quantskeptic.server:app", host=host, port=port)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
