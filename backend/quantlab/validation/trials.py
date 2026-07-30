"""Persistent trial counter, keyed by (strategy, symbol).

The deflated Sharpe needs to know how many parameter configurations have been
evaluated — and honesty demands this accumulate ACROSS runs, not reset every
session. The more you fish the same strategy/symbol, the more the deflation
should penalize you. This registry persists every evaluated config's per-period
Sharpe to disk so that penalty is real.

Reset explicitly (``TrialRegistry.reset``) only when you genuinely start a fresh
search — and know that doing so throws away the multiple-testing correction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TRIALS_DIR = Path.home() / ".cache" / "quantlab" / "trials"


def _key(strategy: str, symbol: str, timeframe: str) -> str:
    return f"{strategy}__{symbol}__{timeframe}".replace("/", "_")


@dataclass
class TrialRegistry:
    trials_dir: Path = field(default_factory=lambda: DEFAULT_TRIALS_DIR)

    def _path(self, strategy: str, symbol: str, timeframe: str) -> Path:
        return self.trials_dir / f"{_key(strategy, symbol, timeframe)}.json"

    def _load(self, path: Path) -> list[float]:
        if not path.exists():
            return []
        return json.loads(path.read_text()).get("sharpes", [])

    def record(self, strategy: str, symbol: str, timeframe: str, sharpes: list[float]) -> None:
        """Append per-period Sharpe values for newly-evaluated configs."""
        path = self._path(strategy, symbol, timeframe)
        self.trials_dir.mkdir(parents=True, exist_ok=True)
        existing = self._load(path)
        existing.extend(float(s) for s in sharpes if s == s)  # skip NaN
        path.write_text(json.dumps({"sharpes": existing}))

    def sharpes(self, strategy: str, symbol: str, timeframe: str) -> list[float]:
        return self._load(self._path(strategy, symbol, timeframe))

    def count(self, strategy: str, symbol: str, timeframe: str) -> int:
        return len(self.sharpes(strategy, symbol, timeframe))

    def reset(self, strategy: str, symbol: str, timeframe: str) -> None:
        path = self._path(strategy, symbol, timeframe)
        if path.exists():
            path.unlink()
