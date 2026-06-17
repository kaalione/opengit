# quantlab

A personal quantitative **backtesting & live advisory** tool. Its job is to be a
**skeptic** — to disprove strategies that lack a real edge — not to confirm what
I hope is true.

> ⚠️ **Analysis only.** This tool is for ANALYSIS AND DECISION SUPPORT. It does
> **NOT** place orders. Trading is manual. Automated execution is explicitly out
> of scope. **Backtested results do not predict future returns. This is not
> financial advice.**

## Core principle (non-negotiable)

Every performance number comes from **real computation on real market data**.
The tool never fabricates, estimates, or "fills in" a metric. If data is
missing, it says so explicitly and refuses to continue (see the CLI behaviour
below). The backtest is deliberately **conservative**: it should never look
better than live trading will.

This skepticism has teeth — it actively defends against the four ways an
honest-looking backtest still lies:

| Lie | Defence (✅ shipped / 🔜 next) |
|-----|-------------------------------|
| **Look-ahead in execution** | ✅ Signals decided on close[T] are filled on open[T+1]. Same-bar-close fills are impossible. Proven by `tests/test_execution_timing.py`. |
| **Look-ahead in indicators** | ✅ Every indicator must pass `assert_no_leakage` (value at T identical truncated vs full-series). Proven by `tests/test_indicator_leakage.py`. |
| **Optimistic risk modelling** | ✅ Costs ON by default; volatility-aware slippage that always hurts. 🔜 sequence-preserving Monte Carlo. |
| **Statistical insignificance** | ✅ Sample-size guard: < 30 closed trades ⇒ verdict leads with "N too small to trust". |
| **Overfitting** | 🔜 Walk-forward/OOS by default, IS-vs-OOS divergence flag, deflated Sharpe. |

## Architecture

```
backend/   Python (uv-managed). All computation lives here — the single source of truth.
  quantlab/
    data/        AssetDataProvider contract; ccxt (crypto) + Tiingo (stocks, deferred); parquet cache.
    indicators/  Leakage-safe indicators + the assert_no_leakage detector. SMA, ATR.
    strategies/  Strategy base + SMA crossover (RSI / momentum are next).
    engine/      Next-bar-open execution, ATR slippage, per-trade cost attribution (vectorbt).
    metrics/     CAGR, Sharpe, Sortino, drawdowns, win rate, profit factor, ... + sample-size guard.
    reporting/   Skeptical verdict + honest text report (with disclaimer).
    cli.py       `quantlab backtest ...`
  tests/         Metrics math, execution timing, indicator leakage, slippage direction.
frontend/  Next.js (TypeScript). Thin — NEVER recomputes metrics; only displays backend numbers.
```

**Annualization is a property of the provider/timeframe, never a global
constant**: crypto daily = 365, daily stocks = 252, intraday derived from bar
size. A test asserts the crypto vs stock Sharpe of the same return stream differ
by exactly √(365/252).

## Running the backend

```bash
cd backend
uv sync                       # install deps (uv-managed)
uv run pytest                 # run the honesty test-suite
uv run quantlab backtest --symbol BTC/USDT --timeframe 1d --years 5 \
    --strategy sma --fast 20 --slow 50
```

Costs are ON by default. A zero-cost ("fantasy") run is impossible without the
explicit `--unrealistic` flag.

### ⚠️ Network note (this matters for the real example)

The build-order step-2 example fetches **real Binance data via ccxt**, which
requires outbound network access to `api.binance.com`. In the current managed
remote environment that host is **not in the egress allowlist**, so the live
fetch fails — and, per the core principle, the CLI reports the failure
explicitly rather than substituting fake data:

```
ERROR: could not fetch real market data.
  Failed to fetch BTC/USDT 1d from binance: ...
This tool refuses to fabricate or estimate prices.
```

To run it for real: add `api.binance.com` to the environment's network egress
allowlist (or run locally with normal internet access).

To see the full pipeline (execution → costs → attribution → metrics → report)
exercised end-to-end **on clearly-labelled synthetic data** — not real prices —
run:

```bash
uv run python examples/demo_synthetic.py
```

## The two honesty tests (build-order step 3)

```bash
uv run pytest tests/test_execution_timing.py tests/test_indicator_leakage.py -v
```

- **(a) No same-bar-close execution** — a signal on bar T fills on bar T+1's
  open, never bar T's close; a final-bar signal cannot execute at all.
- **(b) SMA does not leak** — the SMA at bar T is identical whether computed on
  data truncated at T or on the full series; positive controls prove the
  detector catches a centered window, a `shift(-1)`, and full-series
  normalisation.

## Build status

**Shipped (this milestone):** project scaffold (backend + frontend), data layer
(`AssetDataProvider`, ccxt crypto provider, parquet cache, survivorship marker),
leakage-safe indicators, SMA-crossover strategy, the anti-cheating engine,
metrics + sample-size guard, skeptical reporting/verdict, CLI, and the test
suite (metrics math, execution timing, indicator leakage, slippage direction).

**Deferred to after review:** Tiingo stock fetch, walk-forward/OOS + deflated
Sharpe, Monte Carlo (block bootstrap), the live-trade comparison module, the
dashboard, and the live advisory panel.
