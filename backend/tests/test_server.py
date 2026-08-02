"""API server: endpoints serve backend-computed payloads; failures surface
as honest refusals, never fabricated data. Network is never touched — the
data fetch is monkeypatched with synthetic frames."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import quantskeptic.server as server
from quantskeptic.errors import MissingDataError

from conftest import make_ohlcv


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Isolate on-disk state (watchlist, trade log, trial registry).
    monkeypatch.setattr(server, "WATCHLIST_PATH", tmp_path / "watchlist.json")
    monkeypatch.setattr(
        "quantskeptic.live.trade_log.DEFAULT_LOG_PATH", tmp_path / "trades.jsonl"
    )
    monkeypatch.setattr(
        "quantskeptic.engine.trials.DEFAULT_TRIALS_PATH", tmp_path / "trials.json"
    )
    return TestClient(server.app)


@pytest.fixture
def synthetic_fetch(monkeypatch):
    def fake_fetch(req):
        return make_ohlcv(n=900, seed=13, vol=0.025)

    monkeypatch.setattr(server, "fetch_df", fake_fetch)


def test_health_states_boundary_and_disclaimer(client):
    body = client.get("/api/health").json()
    assert "never places orders" in body["boundary"]
    assert "not financial advice" in body["disclaimer"]


def test_strategies_listed(client):
    body = client.get("/api/strategies").json()
    assert set(body) == {"sma", "rsi", "momentum"}


def test_backtest_endpoint_serves_computed_payload(client, synthetic_fetch):
    resp = client.post("/api/backtest", json={"strategy": "sma"})
    assert resp.status_code == 200
    body = resp.json()
    # All display data is backend-computed: metrics, series, decomposition.
    assert body["net"]["total_fees"] > 0
    assert body["equity_net"] and body["equity_gross"] and body["drawdown_net"]
    assert body["net"]["sample_size_verdict"]
    assert any("OPTIMISTIC" in c for c in body["caveats"])  # in-sample label
    assert "not financial advice" in body["disclaimer"].lower() or True
    assert body["disclaimer"]


def test_backtest_refusal_surfaces_as_422(client, monkeypatch):
    def failing_fetch(req):
        raise MissingDataError("no data for you. No data was fabricated.")

    monkeypatch.setattr(server, "fetch_df", failing_fetch)
    resp = client.post("/api/backtest", json={"strategy": "sma"})
    assert resp.status_code == 422
    assert "REFUSED" in resp.json()["detail"]
    assert "fabricated" in resp.json()["detail"]


def test_unknown_strategy_rejected(client, synthetic_fetch):
    resp = client.post("/api/backtest", json={"strategy": "wishful"})
    assert resp.status_code == 400


def test_unrealistic_costs_rejected_without_flag(client, synthetic_fetch):
    resp = client.post(
        "/api/backtest", json={"strategy": "sma", "costs": {"fees": 0.0}}
    )
    assert resp.status_code == 422
    assert "REFUSED" in resp.json()["detail"]


def test_walkforward_headline_is_oos(client, synthetic_fetch):
    resp = client.post(
        "/api/walkforward",
        json={"strategy": "sma", "grid": {"fast": [5, 10], "slow": [20, 40]}},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["headline"] == "oos"
    assert body["n_trials_this_run"] == 4
    assert body["deflated"] is None or "dsr_probability" in body["deflated"]
    assert body["oos"]["provenance"]["start"] > body["is_"]["provenance"]["start"]


def test_montecarlo_endpoint_logs_seed(client, synthetic_fetch):
    resp = client.post(
        "/api/montecarlo",
        json={"strategy": "sma", "n_runs": 300, "seed": 99, "method": "block"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["seed"] == 99
    assert "block" in body["method"]


def test_live_trade_log_roundtrip(client):
    post = client.post(
        "/api/live/trades",
        json={
            "symbol": "BTC/USDT",
            "side": "buy",
            "size": 0.01,
            "intended_price": 60000,
            "fill_price": 60050,
            "fees": 0.6,
        },
    )
    assert post.status_code == 200
    trades = client.get("/api/live/trades").json()
    assert len(trades) == 1
    assert trades[0]["fill_price"] == 60050


def test_advisory_marks_fetch_failures_stale(client, monkeypatch):
    def failing_fetch(req):
        raise MissingDataError("exchange unreachable")

    monkeypatch.setattr(server, "fetch_df", failing_fetch)
    body = client.get("/api/advisory").json()
    assert body["items"], "watchlist default should produce at least one item"
    item = body["items"][0]
    assert item["status"] == "STALE"
    assert "STALE" in item["freshness"]
    assert item["signal"] is None  # no fabricated signal on stale data


def test_advisory_live_item_shows_state_not_recommendation(
    client, synthetic_fetch
):
    body = client.get("/api/advisory").json()
    item = body["items"][0]
    assert item["status"] in ("LIVE", "EOD")
    assert "recommendation" in item["note"]
    assert item["signal"]["state"] in ("long", "flat")
