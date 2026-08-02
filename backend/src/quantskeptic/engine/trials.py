"""Persistent trial counting.

Every parameter configuration ever evaluated for a (strategy, symbol,
timeframe) triple counts against that strategy's deflated Sharpe — including
configurations tried in PREVIOUS sessions. Forgetting past trials is the
quiet way overfitting sneaks back in, so the count is persisted to disk and
only ever grows.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_TRIALS_PATH = Path(".cache/quantskeptic/trials.json")


class TrialRegistry:
    """Monotonic per-(strategy, symbol, timeframe) trial counter on disk."""

    def __init__(self, path: Path | str | None = None) -> None:
        # Resolved at call time so runtime reconfiguration works.
        self.path = Path(path) if path is not None else DEFAULT_TRIALS_PATH

    @staticmethod
    def _key(strategy: str, symbol: str, timeframe: str) -> str:
        return f"{strategy}|{symbol}|{timeframe}"

    def _load(self) -> dict[str, int]:
        if not self.path.exists():
            return {}
        try:
            return {k: int(v) for k, v in json.loads(self.path.read_text()).items()}
        except Exception:
            # Unreadable registry: refuse to silently reset to zero.
            raise RuntimeError(
                f"Trial registry at {self.path} is corrupt. Fix or delete it "
                "EXPLICITLY — silently resetting would understate the trial "
                "count and inflate every deflated Sharpe."
            )

    def count(self, strategy: str, symbol: str, timeframe: str) -> int:
        return self._load().get(self._key(strategy, symbol, timeframe), 0)

    def record(
        self, strategy: str, symbol: str, timeframe: str, n_new_trials: int
    ) -> int:
        """Add ``n_new_trials`` evaluations; returns the new cumulative count."""
        if n_new_trials < 0:
            raise ValueError("n_new_trials must be >= 0")
        data = self._load()
        key = self._key(strategy, symbol, timeframe)
        data[key] = data.get(key, 0) + n_new_trials
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2, sort_keys=True))
        return data[key]
