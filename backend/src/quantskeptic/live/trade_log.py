"""Append-only log of REAL trades the user executed manually.

JSONL on disk: one trade per line, append-only (an audit trail is only
honest if it can't be silently rewritten). This log is the ground truth the
backtest gets compared against — it is how we catch the backtest lying.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

DEFAULT_LOG_PATH = Path("data/live_trades.jsonl")

_SIDES = ("buy", "sell")


@dataclass(frozen=True)
class LiveTrade:
    """One manually executed real trade."""

    timestamp: str  # ISO-8601, UTC
    symbol: str
    side: str  # 'buy' | 'sell'
    size: float
    intended_price: float  # price at decision time
    fill_price: float  # what was actually paid/received
    fees: float  # absolute fee in quote currency
    strategy: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        if self.side not in _SIDES:
            raise ValueError(f"side must be one of {_SIDES}, got {self.side!r}")
        if self.size <= 0:
            raise ValueError("size must be > 0")
        if self.intended_price <= 0 or self.fill_price <= 0:
            raise ValueError("prices must be > 0")
        if self.fees < 0:
            raise ValueError("fees must be >= 0")
        ts = pd.Timestamp(self.timestamp)
        if ts.tz is None:
            raise ValueError("timestamp must be timezone-aware (UTC ISO-8601)")

    @property
    def realized_slippage_fraction(self) -> float:
        """Signed slippage vs intent; POSITIVE means it cost money.

        Buy: filling above intent hurts. Sell: filling below intent hurts.
        A negative value = price improvement (it happens; we record reality,
        the MODEL is what must never assume improvement).
        """
        if self.side == "buy":
            return (self.fill_price - self.intended_price) / self.intended_price
        return (self.intended_price - self.fill_price) / self.intended_price

    @property
    def realized_fee_fraction(self) -> float:
        return self.fees / (self.size * self.fill_price)


class TradeLog:
    """Append-only JSONL store for :class:`LiveTrade`."""

    def __init__(self, path: Path | str | None = None) -> None:
        # Resolved at call time so runtime reconfiguration works.
        self.path = Path(path) if path is not None else DEFAULT_LOG_PATH

    def append(self, trade: LiveTrade) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(asdict(trade)) + "\n")

    def read_all(self) -> list[LiveTrade]:
        if not self.path.exists():
            return []
        trades: list[LiveTrade] = []
        for lineno, line in enumerate(self.path.read_text().splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                trades.append(LiveTrade(**json.loads(line)))
            except Exception as exc:
                # A corrupt line is REPORTED, not skipped silently.
                raise ValueError(
                    f"Corrupt trade-log line {lineno} in {self.path}: {exc}"
                ) from exc
        return trades
