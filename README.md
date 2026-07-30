# quantskeptic

A personal quantitative backtesting & live trading-**analysis** tool.

> **DISCLAIMER — read this first.** Backtested results do **not** predict
> future returns. This is not financial advice. This disclaimer is printed on
> every report and shown on every dashboard view, by design.

> **HARD BOUNDARY.** This tool **never places orders**. It is analysis and
> decision support only — the user trades manually. There is no execution
> code anywhere in this repository, and none may be added. (Automated
> execution is explicitly out of scope.)

## Mission: be the skeptic

The tool's job is to **disprove** strategies that lack a real edge, not to
confirm hopes. Every performance number comes from real computation on real
historical or live market data. Missing data is reported as missing — never
guessed, never filled in. When in doubt, the tool reports the *worse* number
and says why.

It actively defends against the four ways an honest-looking backtest still
lies:

| Lie | Defense (status) |
| --- | --- |
| **Look-ahead leakage** | Signals decided on bar T's close can only fill at bar T+1's open (tested); every indicator/strategy must pass a truncation-invariance leakage test, re-verified by the engine on every run (tested). ✅ built |
| **Optimistic risk modelling** | Costs on by default; zero-cost runs require an explicit `--unrealistic` flag; slippage is ATR-scaled with a floor and always adverse (tested). ✅ built |
| **Statistical insignificance** | Sample-size guard: below 30 closed trades (configurable) every verdict leads with "N too small to trust". ✅ built |
| **Overfitting** | Walk-forward IS/OOS split, IS-vs-OOS divergence flag, trial counting + deflated Sharpe. 🔜 next phase |

## Current status (phase 1 of the build order)

Built and tested:

- **Backend** (`backend/`, Python 3.11, managed with [uv](https://docs.astral.sh/uv/)):
  - Data layer: `AssetDataProvider` interface; `CcxtProvider` (crypto, default
    binance) with pagination, closed-bars-only guarantee, parquet cache with
    hit/miss reporting, strict OHLCV validation that **refuses** bad data.
    Annualization is a property of provider/timeframe (crypto 365, stocks 252,
    intraday derived) — never a global constant.
  - Backtest engine (vectorbt): next-bar-open fills, adverse ATR-scaled
    slippage, fees, per-trade gross/fees/slippage/net decomposition that is
    asserted to reconcile with the engine's own P&L.
  - Metrics: CAGR, Sharpe, Sortino, max drawdown, avg drawdown recovery, win
    rate, profit factor, exposure, trade count, total fees — risk-free rate
    stated explicitly on every report.
  - Strategies: base class + SMA crossover, RSI mean-reversion, momentum —
    all pass the leakage test.
  - 54 pytest tests, including the two headline honesty proofs (below).
- **Frontend** (`frontend/`, Next.js + TypeScript): scaffold only. Displays
  backend-computed numbers verbatim; **never recomputes metrics**, so the
  dashboard and CLI can never diverge. Dashboard panels, WebSocket push, and
  the live advisory panel come in a later phase.

Deferred to the next phases (per the agreed build order): Tiingo stocks
provider, walk-forward/OOS + deflated Sharpe, Monte Carlo (block bootstrap),
the live comparison module, the dashboard, and the live advisory panel.

## The two honesty proofs

Run them yourself:

```bash
cd backend
uv run pytest tests/test_execution_timing.py tests/test_indicator_leakage.py -v
```

1. **No same-bar-close execution can happen**
   (`tests/test_execution_timing.py`): synthetic data where every close is
   offset +50 from every open makes a cheating fill unmistakable. Tests pin a
   signal at bar T and assert the fill is *exactly* bar T+1's open plus
   adverse slippage; that a signal on the last bar can never fill (an honest
   engine has no next open; a same-bar engine would happily fill it); and
   that a close-spike that triggers a signal cannot be captured by the trade
   it triggers.

2. **Indicators do not leak** (`tests/test_indicator_leakage.py`): for a
   dense sweep of bars T, each indicator (and each full strategy signal
   path) is recomputed on data truncated at T and must equal its full-series
   value at T exactly. Canary tests prove the checker has teeth: a centered
   window, a `shift(-1)`, and a full-series z-score are each caught. The
   engine re-runs this check on every backtest — a leaky strategy is refused
   before a single number is produced.

## Quickstart

```bash
# Backend
cd backend
uv sync
uv run pytest                      # 54 tests

# The phase-1 reference run (requires network access to api.binance.com):
uv run quantskeptic backtest --symbol BTC/USDT --timeframe 1d --years 5 \
    --strategy sma --param fast=20 --param slow=50

# Frontend (scaffold)
cd ../frontend
npm install
npm run dev
```

If market data cannot be fetched, the tool **refuses and says so** — it never
substitutes synthetic or cached-stale data silently. (Note: sandboxed CI/dev
environments often block exchange APIs; run the reference command on a
machine with access to `api.binance.com`, or add that host to the
environment's network allowlist.)

## Configuration

Copy `.env.example` to `.env`. Keys are read from the environment; none are
required for public crypto OHLCV.

Cost model defaults (all conservative, all overridable per run):

- fees `0.1%` per side
- slippage `max(5% of ATR(14), 0.05% floor)`, always adverse
- risk-free rate `0%` (stated on every report)
- sample-size threshold: `30` closed trades

## Repository layout

```
backend/
  src/quantskeptic/
    data/         # providers, cache, validation  (# SURVIVORSHIP RISK marker)
    strategies/   # base + sma / rsi / momentum
    engine/       # costs, backtest, metrics, report
    indicators.py # causal indicators only
    leakage.py    # truncation-invariance leakage checker (used by engine + tests)
    cli.py        # analysis-only CLI
  tests/
frontend/         # Next.js scaffold, display-only
```

> **DISCLAIMER (again, on purpose).** Backtested results do not predict
> future returns. This is not financial advice.
