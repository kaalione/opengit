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

| Lie | Defense (all tested) |
| --- | --- |
| **Look-ahead leakage** | Signals decided on bar T's close can only fill at bar T+1's open; every indicator/strategy must pass a truncation-invariance leakage test, re-verified by the engine on every run. |
| **Optimistic risk modelling** | Costs on by default; zero-cost runs require an explicit `--unrealistic` flag; slippage is ATR-scaled with a floor and always adverse. Monte Carlo defaults to a streak-preserving block bootstrap; the i.i.d. shuffle is labelled "OPTIMISTIC on drawdown". Live-vs-backtest comparison flags when the model is kinder than observed reality. |
| **Statistical insignificance** | Sample-size guard: below 30 closed trades (configurable) every verdict leads with "N too small to trust". Deflated Sharpe reports P[skill] next to the raw Sharpe. |
| **Overfitting** | Walk-forward IS/OOS split (headline = OOS only), IS-vs-OOS divergence flag, persistent cross-session trial counting + deflated Sharpe (Bailey & López de Prado). |

## Current status

Built and tested (103 pytest tests):

- **Data layer**: `AssetDataProvider` interface; `CcxtProvider` (crypto,
  default binance, genuinely live) and `TiingoProvider` (US stocks, free
  tier = end-of-day; split+dividend adjusted prices asserted, unadjusted
  data refused). Pagination, closed-bars-only guarantee, parquet cache with
  hit/miss reporting, strict validation that **refuses** bad data.
  Annualization is provider/timeframe-scoped (crypto 365, stocks 252,
  intraday derived) — never a global constant.
- **Backtest engine** (vectorbt): next-bar-open fills, adverse ATR-scaled
  slippage, fees, per-trade gross/fees/slippage/net decomposition asserted
  to reconcile with the engine's own P&L.
- **Overfitting defense**: `walkforward` selects params in-sample, reports
  headline metrics out-of-sample only (IS-only output exists only behind an
  explicit flag, labelled OPTIMISTIC); overfit flag when OOS Sharpe < 50%
  of IS Sharpe; trial counts persist across sessions (a corrupt registry
  refuses to silently reset); deflated Sharpe via stdlib NormalDist.
- **Monte Carlo**: stationary block bootstrap of realized bar returns
  (default, preserves losing streaks) and i.i.d. trade shuffle (explicitly
  labelled optimistic); 10,000 runs default; seeded RNG with the seed
  logged on every report; P(loss), return percentiles (5/25/50/75/95),
  worst-case drawdown.
- **Live comparison**: append-only JSONL log of real manual trades
  (`log-trade`), report comparing real fills vs modeled slippage/fees, with
  a "MODEL TOO KIND — raise the slippage parameters" suggestion when
  reality is consistently worse than the model.
- **Metrics**: CAGR, Sharpe, Sortino, max drawdown, avg drawdown recovery,
  win rate, profit factor, exposure, trade count, total fees — risk-free
  rate stated explicitly on every report.
- **API server** (FastAPI): thin REST + WebSocket push (~5s refresh);
  failures surface as STALE with the error, never extrapolated; Tiingo
  stocks are freshness-capped at "yesterday's close".
- **Dashboard** (Next.js/TS): cost attribution front and center (gross /
  fees / slippage / net + costs as % of gross), verdict panel that can never
  show green for low-N/overfit/insignificant strategies, gross-vs-net
  equity overlay, drawdown chart, sortable OOS comparison table, trade log,
  live-vs-backtest panel with trade entry, live advisory strip
  (state readouts, never recommendations), LIVE / EOD / STALE indicators.
  Displays backend numbers verbatim; **never recomputes**.

Not yet built (known limitations, stated rather than papered over):
rolling multi-fold walk-forward (current split is single anchored IS/OOS),
size-dependent slippage, Monte Carlo re-running strategies on resampled
price paths (current default resamples the strategy's realized bar
returns), universe screening (blocked by the `# SURVIVORSHIP RISK` marker
until delisted names are handled).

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
uv run pytest                      # 103 tests

# The honest default: walk-forward (params IS, headline OOS, deflated Sharpe)
uv run quantskeptic walkforward --symbol BTC/USDT --timeframe 1d --years 5 \
    --strategy sma

# Single-split backtest (prints an OPTIMISTIC in-sample warning by design):
uv run quantskeptic backtest --symbol BTC/USDT --timeframe 1d --years 5 \
    --strategy sma --param fast=20 --param slow=50

# Monte Carlo (block bootstrap, seed logged):
uv run quantskeptic montecarlo --symbol BTC/USDT --strategy sma

# Log a real trade you executed manually + compare vs the model:
uv run quantskeptic log-trade --symbol BTC/USDT --side buy --size 0.01 \
    --intended 60000 --fill 60030 --fees 0.6
uv run quantskeptic live-report

# API server for the dashboard:
uv run quantskeptic serve          # http://127.0.0.1:8000

# Dashboard:
cd ../frontend
npm install
npm run dev                        # http://localhost:3000
```

(All market-data commands require network access to the exchange /
Tiingo; see the note below.)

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
