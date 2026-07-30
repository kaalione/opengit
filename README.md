# quant-tool

Personal quantitative backtesting & live trading-analysis tool.

> **ANALYSIS AND DECISION SUPPORT ONLY.** This tool **never places orders**.
> All trading is manual; automated execution is explicitly out of scope.
>
> **DISCLAIMER:** Backtested results do not predict future returns. This is
> not financial advice.

## Core principle

Every performance number comes from real computation on real historical or
live market data. Nothing is fabricated, estimated, or "filled in". If data is
missing, the tool says so explicitly and refuses to produce numbers. The
backtest is deliberately conservative — it should never look better than live
trading will. The tool's job is to *disprove* strategies that lack a real
edge, and to defend against the four ways an honest-looking backtest still
lies: **overfitting**, **optimistic risk modelling**, **statistical
insignificance**, and **look-ahead leakage**.

## Honesty guarantees (enforced in code, proven by tests)

| Guarantee | Where enforced | Test |
|---|---|---|
| Signals on bar T's close fill at bar T+1's **open** — same-bar-close execution is impossible (no config to enable it) | `engine/backtest.py` | `tests/test_execution_timing.py` |
| Indicators cannot leak future data: value at T is identical whether computed on data truncated at T or the full series | `indicators/` | `tests/test_indicator_leakage.py` (also proves the checker catches deliberately leaky indicators) |
| Zero-cost backtests require an explicit `--unrealistic` flag | `engine/costs.py` | `test_zero_cost_backtest_requires_explicit_unrealistic_flag` |
| Slippage is volatility-aware (fraction of prior-bar ATR, floored at 0.05%/side) and **always adverse** | `engine/slippage.py` | `tests/test_slippage.py` |
| Per-trade accounting identity `net = gross − fees − slippage` must reconcile or the engine refuses to report | `engine/backtest.py` | `test_accounting_identity_*` |
| Annualization comes from the provider/timeframe (crypto 1d→365, stocks 1d→252), never a global constant | `data/base.py` | `test_annualization_crypto_vs_stock_sqrt_ratio` (pins the exact √(365/252) Sharpe ratio) |
| Below 30 closed trades the verdict leads with "N too small to trust" | `metrics.py` | `test_sample_size_guard_flags_low_n` |
| Stocks refuse unadjusted prices unless explicitly overridden | `engine/backtest.py` | `test_engine_refuses_unadjusted_stock_prices` |
| Missing data → explicit `DataUnavailableError`, never a substitute | `data/` | CLI exits 1 with "DATA UNAVAILABLE" |

The risk-free rate assumption (default 0%) is printed on every report, and
every report carries the disclaimer.

## Layout

```
backend/    Python (uv). Data layer, honest backtest engine (vectorbt),
            metrics, strategies, CLI. `uv run pytest` runs the proof tests.
frontend/   Next.js (TypeScript). Placeholder until phase-1 review. Design
            rule: the frontend NEVER recomputes metrics — it only displays
            backend-produced numbers (REST + WebSocket push later).
```

## Quickstart (backend)

```bash
cd backend
uv sync
uv run pytest                     # 36 tests, all offline/deterministic

# The phase-1 end-to-end example (needs network access to binance):
uv run quant backtest --symbol BTC/USDT --timeframe 1d --years 5 \
    --strategy sma_crossover --param fast=20 --param slow=50 --trades
```

Strategies: `sma_crossover`, `rsi_mean_reversion`, `momentum` — all
parameterizable via repeated `--param key=value`.

> **Note for Claude Code web sessions:** the sandbox's network allowlist
> blocks market-data hosts by default. To run real fetches there, add
> `api.binance.com` (and optionally `data-api.binance.vision`) to the
> environment's network egress settings. The tool fails loudly and computes
> nothing when data is unreachable — by design.

## Configuration

Copy `.env.example` to `.env`. `TIINGO_API_KEY` will be used by the stock
provider (next phase). OHLCV is cached to parquet under
`~/.cache/quant_tool/ohlcv/`, keyed by (provider, symbol, timeframe); cache
hits/misses are logged on every fetch.

## Roadmap (phase-gated)

- [x] **Phase 1** — scaffold, data layer (ccxt/binance + parquet cache),
      honest engine, metrics with sample-size guard, 3 leakage-proof
      strategies, CLI, proof tests.
- [ ] Phase-1 review (you are here)
- [ ] Tiingo stock provider (split/dividend-adjusted, asserted)
- [ ] Walk-forward IS/OOS + divergence flag + trial counting + deflated Sharpe
- [ ] Monte Carlo (block bootstrap by default, seeded & logged)
- [ ] Live trade log + live-vs-backtest gap report
- [ ] Dashboard (cost attribution first) + WebSocket live updates
- [ ] Live advisory panel (signal state + backtested edge + live gap; never a
      recommendation)

## Known risks kept visible

- `# SURVIVORSHIP RISK` marker in `backend/src/quant_tool/data/base.py`:
  single named symbols are fine, but universe screening must not be added
  without a point-in-time (delisting-aware) universe source.
- Tiingo free tier is end-of-day: the future liveness indicator must cap
  stock freshness at "yesterday's close", never implying intraday liveness.
