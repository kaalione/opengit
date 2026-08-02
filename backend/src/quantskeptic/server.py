"""FastAPI server: thin API + WebSocket push for the dashboard.

- The frontend only DISPLAYS what this server computed (single source of
  truth shared with the CLI).
- Near-real-time means second-level freshness for crypto; Tiingo stocks are
  END-OF-DAY and their freshness is capped at "yesterday's close" — the
  payload says so instead of pretending.
- A failed data fetch flips the feed to STALE with the error and the last
  successful timestamp. Nothing is extrapolated to look alive.
- NO ORDER EXECUTION. There is no endpoint that trades, and none may be
  added.

Run:  uv run uvicorn quantskeptic.server:app --port 8000
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import config
from .data import CcxtProvider, TiingoProvider
from .engine import CostModel, run_backtest
from .engine.montecarlo import DEFAULT_N_RUNS, DEFAULT_SEED, block_bootstrap, iid_trade_shuffle
from .engine.serialize import backtest_payload, montecarlo_payload, walkforward_payload
from .engine.walkforward import walk_forward
from .errors import QuantSkepticError
from .live import TradeLog, LiveTrade, compare_live_vs_model, signal_state
from .strategies import STRATEGY_REGISTRY

REFRESH_SECONDS = 5.0
WATCHLIST_PATH = Path(".cache/quantskeptic/watchlist.json")

DEFAULT_WATCHLIST = [
    {
        "provider": "ccxt:binance",
        "symbol": "BTC/USDT",
        "timeframe": "1d",
        "strategy": "sma",
        "params": {"fast": 20, "slow": 50},
        "years": 5,
    }
]

from contextlib import asynccontextmanager


@asynccontextmanager
async def _lifespan(_: FastAPI):
    task = asyncio.create_task(_push_loop())
    yield
    task.cancel()


app = FastAPI(
    title="quantskeptic",
    description=(
        "Honest backtesting & trading analysis. ANALYSIS ONLY — this API "
        "never places orders. " + config.DISCLAIMER
    ),
    lifespan=_lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Request models
# --------------------------------------------------------------------------

class CostsIn(BaseModel):
    fees: float = config.DEFAULT_FEES
    slippage_atr_fraction: float = config.DEFAULT_SLIPPAGE_ATR_FRACTION
    slippage_floor: float = config.DEFAULT_SLIPPAGE_FLOOR
    unrealistic: bool = False

    def build(self) -> CostModel:
        return CostModel(
            fees=self.fees,
            slippage_atr_fraction=self.slippage_atr_fraction,
            slippage_floor=self.slippage_floor,
            allow_unrealistic=self.unrealistic,
        )


class BacktestIn(BaseModel):
    provider: str = "ccxt:binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "1d"
    years: float = 5.0
    strategy: str = "sma"
    params: dict[str, Any] = Field(default_factory=dict)
    costs: CostsIn = Field(default_factory=CostsIn)
    min_trades: int = config.MIN_TRADES_FOR_CONFIDENCE
    init_cash: float = config.DEFAULT_INIT_CASH


class WalkForwardIn(BacktestIn):
    # Param grid: name -> list of values. Defaults per strategy below.
    grid: dict[str, list[Any]] | None = None
    is_fraction: float = 0.7
    divergence_threshold: float = 0.5


class MonteCarloIn(BacktestIn):
    n_runs: int = DEFAULT_N_RUNS
    seed: int = DEFAULT_SEED
    method: str = "block"  # 'block' (default) | 'iid_trades' (OPTIMISTIC)


class LiveTradeIn(BaseModel):
    timestamp: str | None = None  # default: now (UTC)
    symbol: str
    side: str
    size: float
    intended_price: float
    fill_price: float
    fees: float
    strategy: str | None = None
    note: str | None = None


DEFAULT_GRIDS: dict[str, dict[str, list[Any]]] = {
    "sma": {"fast": [10, 20, 30], "slow": [50, 100, 150]},
    "rsi": {"period": [7, 14, 21], "oversold": [20, 30], "exit_level": [55, 70]},
    "momentum": {"lookback": [30, 60, 90, 120]},
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def make_provider(name: str):
    if name.startswith("ccxt:"):
        return CcxtProvider(exchange_id=name.split(":", 1)[1])
    if name == "tiingo":
        return TiingoProvider()
    raise HTTPException(400, f"Unknown provider {name!r}")


def fetch_df(req: BacktestIn) -> pd.DataFrame:
    provider = make_provider(req.provider)
    end = pd.Timestamp.now(tz=timezone.utc)
    start = end - pd.Timedelta(days=round(req.years * 365.25))
    return provider.get_ohlcv(req.symbol, req.timeframe, start=start, end=end)


def build_strategy(name: str, params: dict[str, Any]):
    if name not in STRATEGY_REGISTRY:
        raise HTTPException(400, f"Unknown strategy {name!r}")
    try:
        return STRATEGY_REGISTRY[name](**params)
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, f"Bad params for {name}: {exc}")


def refuse(exc: QuantSkepticError) -> HTTPException:
    """Domain refusals surface verbatim: the honest error IS the response."""
    return HTTPException(status_code=422, detail=f"REFUSED: {exc}")


def load_watchlist() -> list[dict[str, Any]]:
    if WATCHLIST_PATH.exists():
        return json.loads(WATCHLIST_PATH.read_text())
    return DEFAULT_WATCHLIST


def save_watchlist(items: list[dict[str, Any]]) -> None:
    WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(json.dumps(items, indent=2))


# --------------------------------------------------------------------------
# REST endpoints
# --------------------------------------------------------------------------

@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "disclaimer": config.DISCLAIMER,
        "boundary": "This API analyses only. It never places orders.",
    }


@app.get("/api/strategies")
def strategies() -> dict[str, Any]:
    return {
        name: {"default_grid": DEFAULT_GRIDS.get(name, {})}
        for name in STRATEGY_REGISTRY
    }


@app.get("/api/watchlist")
def get_watchlist() -> list[dict[str, Any]]:
    return load_watchlist()


@app.put("/api/watchlist")
def put_watchlist(items: list[dict[str, Any]]) -> dict[str, str]:
    save_watchlist(items)
    return {"status": "saved"}


@app.post("/api/backtest")
def api_backtest(req: BacktestIn) -> dict[str, Any]:
    """Single-split backtest. Labelled OPTIMISTIC (in-sample) — the
    walk-forward endpoint is the honest default for evaluating an edge."""
    try:
        df = fetch_df(req)
        result = run_backtest(
            df,
            build_strategy(req.strategy, req.params),
            costs=req.costs.build(),
            init_cash=req.init_cash,
            min_trades=req.min_trades,
        )
    except QuantSkepticError as exc:
        raise refuse(exc)
    payload = backtest_payload(result)
    payload["caveats"] = [
        "OPTIMISTIC: single-split, in-sample result — parameters were not "
        "validated out-of-sample. Use /api/walkforward for the honest verdict."
    ]
    return payload


@app.post("/api/walkforward")
def api_walkforward(req: WalkForwardIn) -> dict[str, Any]:
    grid = req.grid or DEFAULT_GRIDS.get(req.strategy)
    if not grid:
        raise HTTPException(400, f"No param grid for strategy {req.strategy!r}")
    build_strategy(req.strategy, req.params or {})  # validates name early
    try:
        df = fetch_df(req)
        wf = walk_forward(
            df,
            STRATEGY_REGISTRY[req.strategy],
            grid,
            costs=req.costs.build(),
            is_fraction=req.is_fraction,
            divergence_threshold=req.divergence_threshold,
            init_cash=req.init_cash,
            min_trades=req.min_trades,
        )
    except QuantSkepticError as exc:
        raise refuse(exc)
    return walkforward_payload(wf)


@app.post("/api/montecarlo")
def api_montecarlo(req: MonteCarloIn) -> dict[str, Any]:
    try:
        df = fetch_df(req)
        result = run_backtest(
            df,
            build_strategy(req.strategy, req.params),
            costs=req.costs.build(),
            init_cash=req.init_cash,
            min_trades=req.min_trades,
        )
        if req.method == "block":
            returns = result.equity_net.pct_change().dropna()
            mc = block_bootstrap(returns, n_runs=req.n_runs, seed=req.seed)
        elif req.method == "iid_trades":
            closed = result.trades[result.trades["status"] == "closed"]
            trade_returns = closed["net_pnl"] / req.init_cash
            mc = iid_trade_shuffle(trade_returns, n_runs=req.n_runs, seed=req.seed)
        else:
            raise HTTPException(400, f"Unknown method {req.method!r}")
    except QuantSkepticError as exc:
        raise refuse(exc)
    except ValueError as exc:
        raise HTTPException(422, f"REFUSED: {exc}")
    return montecarlo_payload(mc)


@app.get("/api/live/trades")
def get_live_trades() -> list[dict[str, Any]]:
    from dataclasses import asdict

    return [asdict(t) for t in TradeLog().read_all()]


@app.post("/api/live/trades")
def post_live_trade(t: LiveTradeIn) -> dict[str, str]:
    """Record a trade the user executed MANUALLY elsewhere. This endpoint
    logs history; it does not (and can not) place orders."""
    ts = t.timestamp or datetime.now(timezone.utc).isoformat()
    try:
        trade = LiveTrade(
            timestamp=ts,
            symbol=t.symbol,
            side=t.side,
            size=t.size,
            intended_price=t.intended_price,
            fill_price=t.fill_price,
            fees=t.fees,
            strategy=t.strategy,
            note=t.note,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    TradeLog().append(trade)
    return {"status": "logged"}


@app.get("/api/live/report")
def live_report() -> dict[str, Any]:
    """Live-vs-backtest comparison over all logged trades."""
    trades = TradeLog().read_all()
    market_data: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    for symbol in sorted({t.symbol for t in trades}):
        item = next(
            (w for w in load_watchlist() if w["symbol"] == symbol),
            {"provider": "ccxt:binance", "timeframe": "1d", "years": 2},
        )
        try:
            market_data[symbol] = fetch_df(
                BacktestIn(
                    provider=item.get("provider", "ccxt:binance"),
                    symbol=symbol,
                    timeframe=item.get("timeframe", "1d"),
                    years=item.get("years", 2),
                )
            )
        except QuantSkepticError as exc:
            errors[symbol] = str(exc)
    comparison = compare_live_vs_model(trades, market_data)
    from dataclasses import asdict

    return {
        "summary": comparison.describe(),
        "n_trades": comparison.n_trades,
        "n_with_model": comparison.n_with_model,
        "n_excluded_no_data": comparison.n_excluded_no_data,
        "mean_realized_slippage": comparison.mean_realized_slippage,
        "mean_modeled_slippage": comparison.mean_modeled_slippage,
        "mean_slippage_gap": comparison.mean_slippage_gap,
        "share_exceeding_model": comparison.share_exceeding_model,
        "mean_fee_gap": comparison.mean_fee_gap,
        "total_cost_gap_amount": comparison.total_cost_gap_amount,
        "suggestion": comparison.suggestion,
        "per_trade": [
            {
                "trade": asdict(c.trade),
                "modeled_slippage": c.modeled_slippage,
                "slippage_gap": c.slippage_gap,
                "fee_gap": c.fee_gap,
                "cost_gap_amount": c.cost_gap_amount,
            }
            for c in comparison.per_trade
        ],
        "data_errors": errors,
        "disclaimer": config.DISCLAIMER,
    }


# --------------------------------------------------------------------------
# Live advisory + WebSocket push
# --------------------------------------------------------------------------

def _advisory_item(item: dict[str, Any]) -> dict[str, Any]:
    """One watchlist entry -> signal state + freshness. Failures are STALE,
    never silently extrapolated."""
    now = datetime.now(timezone.utc)
    provider_name = item.get("provider", "ccxt:binance")
    base: dict[str, Any] = {
        "symbol": item["symbol"],
        "timeframe": item.get("timeframe", "1d"),
        "strategy": item.get("strategy", "sma"),
        "params": item.get("params", {}),
        "provider": provider_name,
        "checked_at": now.isoformat(),
    }
    try:
        provider = make_provider(provider_name)
        req = BacktestIn(
            provider=provider_name,
            symbol=item["symbol"],
            timeframe=item.get("timeframe", "1d"),
            years=item.get("years", 5),
        )
        df = fetch_df(req)
        strat = build_strategy(base["strategy"], base["params"])
        state = signal_state(strat, df)
        liveness = getattr(provider, "liveness", "unknown")
        if liveness == "eod":
            freshness = (
                "EOD-CAPPED: stock data is end-of-day; freshest possible view "
                "is yesterday's close. Not live intraday."
            )
        else:
            freshness = "LIVE (last closed bar; forming candle excluded)"
        base.update(
            {
                "status": "LIVE" if liveness == "realtime" else "EOD",
                "freshness": freshness,
                "last_bar": str(df.index[-1]),
                "signal": {
                    "state": state.state,
                    "since": state.since,
                    "detail": state.detail,
                    "sentence": state.sentence(),
                },
                "note": "State readout only — never a recommendation to act.",
            }
        )
    except (QuantSkepticError, HTTPException) as exc:
        detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
        base.update(
            {
                "status": "STALE",
                "freshness": f"STALE — data fetch failed: {detail}",
                "signal": None,
            }
        )
    return base


@app.get("/api/advisory")
def advisory() -> dict[str, Any]:
    items = [_advisory_item(w) for w in load_watchlist()]
    return {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "items": items,
        "note": (
            "Signals are state readouts paired with backtested edge and "
            "live-vs-backtest gap elsewhere in the dashboard. Never "
            "recommendations."
        ),
        "disclaimer": config.DISCLAIMER,
    }


class _WsHub:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def drop(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead = []
        for ws in self.clients:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.drop(ws)


hub = _WsHub()


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await hub.connect(ws)
    try:
        while True:
            await ws.receive_text()  # keepalive pings from client
    except WebSocketDisconnect:
        hub.drop(ws)


async def _push_loop() -> None:
    while True:
        if hub.clients:
            payload = await asyncio.to_thread(advisory)
            payload["type"] = "advisory_update"
            await hub.broadcast(payload)
        await asyncio.sleep(REFRESH_SECONDS)
