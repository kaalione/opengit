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
    typer.echo(render_report(result))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
