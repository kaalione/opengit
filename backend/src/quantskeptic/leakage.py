"""Look-ahead leakage detection.

The contract for every indicator and every strategy signal in this codebase:
the value at bar T must be computable from data up to and including bar T's
close, and NOTHING after it. No centered windows, no ``.shift(-n)``, no
full-series normalization that peeks at the future.

The check here is behavioural, not static: compute on the full series, then
recompute on the series truncated at bar T, and demand the value at T is
identical. A leaky computation cannot pass this for all T because its value
at T changes when the future is removed.

This module is used both by the test suite and by the backtest engine itself
(the engine re-verifies the strategy it is about to run — skepticism by
default).
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Union

import numpy as np
import pandas as pd

from .errors import LeakageError

FrameOrSeries = Union[pd.Series, pd.DataFrame]
Compute = Callable[[pd.DataFrame], FrameOrSeries]


def _values_equal(a: object, b: object, rtol: float, atol: float) -> bool:
    """Compare two scalar values, treating NaN == NaN as equal."""
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return bool(a) == bool(b)
    fa, fb = float(a), float(b)  # type: ignore[arg-type]
    if math.isnan(fa) and math.isnan(fb):
        return True
    return math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)


def check_causality(
    compute: Compute,
    data: pd.DataFrame,
    check_points: Iterable[int] | None = None,
    rtol: float = 1e-9,
    atol: float = 1e-12,
    name: str = "computation",
) -> None:
    """Raise :class:`LeakageError` if ``compute`` uses future information.

    Args:
        compute: Function taking an OHLCV DataFrame and returning a Series or
            DataFrame aligned to its index (indicator values or signals).
        data: Full OHLCV history to test against.
        check_points: Integer bar positions T to test. Defaults to a spread of
            positions across the series (early, middle, late, last).
        rtol / atol: Numeric tolerances. NaN at T in both computations counts
            as equal (warm-up periods are fine).
        name: Label used in the error message.

    Raises:
        LeakageError: if any checked bar's value differs between the full
            series and the series truncated at that bar.
    """
    n = len(data)
    if n < 3:
        raise ValueError("Need at least 3 bars to check causality.")
    if check_points is None:
        # Spread of positions incl. the last bar; skip bar 0 (trivial).
        check_points = sorted({n // 4, n // 2, (3 * n) // 4, n - 2, n - 1})
    full = compute(data)

    for t in check_points:
        if not (0 <= t < n):
            raise ValueError(f"check point {t} outside series of length {n}")
        truncated = compute(data.iloc[: t + 1])
        full_at_t = full.iloc[t]
        trunc_at_t = truncated.iloc[-1]
        if isinstance(full, pd.DataFrame):
            pairs = [
                (col, full_at_t[col], trunc_at_t[col]) for col in full.columns
            ]
        else:
            pairs = [(getattr(full, "name", "value"), full_at_t, trunc_at_t)]
        for col, a, b in pairs:
            if not _values_equal(a, b, rtol=rtol, atol=atol):
                raise LeakageError(
                    f"LOOK-AHEAD LEAKAGE in {name!r}: value of {col!r} at bar "
                    f"{t} ({data.index[t]}) is {a!r} when computed on the "
                    f"full series but {b!r} when the series is truncated at "
                    f"that bar. The computation is using future data."
                )
