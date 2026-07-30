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
| **Optimistic risk modelling** | ✅ Costs ON by default; volatility-aware slippage that always hurts; sequence-preserving Monte Carlo (block bootstrap) that preserves loss streaks. |
| **Statistical insignificance** | ✅ Sample-size guard: < 30 closed trades ⇒ verdict leads with "N too small to trust". |
| **Overfitting** | ✅ Walk-forward/OOS by default (headline = OOS), IS-vs-OOS divergence flag, trial counting + deflated Sharpe (Bailey & López de Prado). |

## Architecture

```
backend/   Python (uv-managed). All computation lives here — the single source of truth.
  quantlab/
    data/        AssetDataProvider contract; ccxt (crypto) + Tiingo (stocks, deferred); parquet cache.
    indicators/  Leakage-safe indicators + the assert_no_leakage detector. SMA, ATR, RSI, ROC.
    strategies/  Strategy base + SMA crossover, RSI mean-reversion, momentum.
    engine/      Next-bar-open execution, ATR slippage, per-trade cost attribution (vectorbt).
    metrics/     CAGR, Sharpe, Sortino, drawdowns, win rate, profit factor, ... + sample-size guard.
    validation/  Walk-forward / OOS, trial registry, deflated Sharpe (overfitting defense).
    montecarlo/  Stationary block bootstrap (+ i.i.d. trade shuffle, labelled OPTIMISTIC).
    reporting/   Skeptical verdict (gated by OOS + deflation + N) + honest text report.
    cli.py       `quantlab backtest | walkforward | montecarlo ...`
  tests/         Metrics, execution timing, leakage, slippage, walk-forward, deflated Sharpe, Monte Carlo.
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

### Overfitting defense & robustness (this milestone)

```bash
# Walk-forward: optimize params on in-sample, report OUT-OF-SAMPLE as headline,
# plus IS-vs-OOS divergence flag and trial-counted deflated Sharpe.
uv run quantlab walkforward --symbol BTC/USDT --strategy sma --years 5

# Monte Carlo: sequence-preserving block bootstrap (default 10,000 runs, seed
# logged). Use --method iid for the trade-shuffle (labelled OPTIMISTIC).
uv run quantlab montecarlo --symbol BTC/USDT --strategy sma --runs 10000
```

The verdict is **gated**: a strategy that is low-N, fails out-of-sample, or has
an unconvincing deflated Sharpe can never show a green light, no matter how good
its in-sample numbers look. Trial counts persist across runs (the more you fish
the same strategy/symbol, the harder the deflation) — reset with `--reset-trials`.

> **Monte Carlo runtime:** the honest default is 10,000 full re-runs of the
> strategy on resampled paths; on ~5 years of daily bars that is on the order of
> minutes. Lower `--runs` for a quick look.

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

**Milestone 1 — foundation:** project scaffold (backend + frontend), data layer
(`AssetDataProvider`, ccxt crypto provider, parquet cache, survivorship marker),
leakage-safe indicators, SMA-crossover strategy, the anti-cheating engine,
metrics + sample-size guard, skeptical reporting/verdict, CLI.

**Milestone 2 — overfitting defense & robustness (current):** RSI mean-reversion
and momentum strategies; walk-forward / OOS validation (headline = OOS) with
IS-vs-OOS divergence flag; persistent trial counting + deflated Sharpe (Bailey &
López de Prado); sequence-preserving Monte Carlo (stationary block bootstrap,
seeded) plus the labelled-OPTIMISTIC i.i.d. trade shuffle; verdict gating on
OOS/deflation/sample-size; `walkforward` and `montecarlo` CLI subcommands. Test
suite now 42 tests.

**Deferred to after review:** Tiingo stock fetch, the live-trade comparison
module, the dashboard, and the live advisory panel.
