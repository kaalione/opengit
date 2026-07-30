"""Look-ahead leakage detection for indicators.

The test: compute the indicator on the full series, then truncate the input
at bar T and recompute. If the indicator is causal, the value at T is
identical in both computations — the future data present in the full series
must not be able to change the past. Any mismatch means the indicator is
leaking future information (centered window, negative shift, full-series
normalization, ...), and any backtest built on it is dishonest.
"""

from __future__ import annotations

from typing import Callable, Iterable, Union

import numpy as np
import pandas as pd

SeriesOrFrame = Union[pd.Series, pd.DataFrame]


class LeakageError(AssertionError):
    """Raised when an indicator's value at T changes once future bars exist."""


def check_no_leakage(
    indicator_fn: Callable[[SeriesOrFrame], pd.Series],
    data: SeriesOrFrame,
    check_points: Iterable[int] | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> None:
    """Assert ``indicator_fn`` is causal on ``data``; raise :class:`LeakageError`.

    Args:
        indicator_fn: maps a price Series (or OHLCV DataFrame) to an indicator
            Series aligned to the same index.
        data: the input series/frame to probe.
        check_points: integer bar positions T to test. Defaults to a spread of
            positions across the series (including the final bar).
        rtol/atol: float tolerance; exact recursive filters pass much tighter,
            this absorbs benign float noise only.
    """
    n = len(data)
    if n < 3:
        raise ValueError("Need at least 3 bars to test for leakage")
    full = indicator_fn(data)
    if len(full) != n:
        raise ValueError("Indicator output must align 1:1 with the input index")

    if check_points is None:
        check_points = sorted({n // 4, n // 2, (3 * n) // 4, n - 2, n - 1} - {0, 1})

    for t in check_points:
        truncated = indicator_fn(data.iloc[: t + 1])
        a = full.iloc[t]
        b = truncated.iloc[-1]
        both_nan = pd.isna(a) and pd.isna(b)
        if not both_nan and not np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True):
            raise LeakageError(
                f"Indicator leaks future data: value at bar {t} is {a!r} when "
                f"computed on the full series but {b!r} when the series is "
                f"truncated at bar {t}. A causal indicator must give identical "
                "values — this one is using information from after bar "
                f"{t}."
            )
