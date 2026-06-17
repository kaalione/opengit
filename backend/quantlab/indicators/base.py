"""Indicator leakage detection.

An indicator "leaks" if its value at bar T depends on data from bars later than
T — a centered window, a ``.shift(-n)``, a full-series normalization that peeks
at the future. Such an indicator could never have produced that value live at
time T, so any backtest using it is fiction.

:func:`assert_no_leakage` is the universal guard: it recomputes the indicator on
history truncated at bar T and asserts the value at T is identical to the value
computed on the full series. Every indicator in this package must pass it, and
every strategy's indicators are checked against it in the test-suite.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

#: A pluggable indicator: maps an OHLCV (or close) frame/series to a Series whose
#: value at bar T is the indicator value decided on bar T's close.
IndicatorFn = Callable[[pd.DataFrame | pd.Series], pd.Series]


class LeakageError(AssertionError):
    """Raised when an indicator's value at T changes once future bars exist."""


def assert_no_leakage(
    indicator: IndicatorFn,
    data: pd.DataFrame | pd.Series,
    *,
    check_points: int = 25,
    atol: float = 1e-9,
    rtol: float = 1e-9,
) -> None:
    """Assert ``indicator`` does not use future data.

    For a sample of bars T, recompute the indicator on ``data`` truncated at T
    (inclusive) and compare its value at T to the full-series value at T. If they
    differ, the indicator is reading the future.

    Args:
        indicator: The indicator function under test.
        data: Input series/frame to probe with.
        check_points: How many trailing bars T to test (spread across history).
        atol/rtol: Numerical tolerances.

    Raises:
        LeakageError: if any tested bar's value depends on future data.
    """
    full = indicator(data)
    if not isinstance(full, pd.Series):
        raise TypeError("indicator must return a pandas Series")

    n = len(data)
    # Probe a spread of bars, biased toward the end where windows are full.
    candidate_positions = sorted(set(np.linspace(1, n - 1, num=min(check_points, n - 1), dtype=int)))

    for t in candidate_positions:
        truncated = data.iloc[: t + 1]
        partial = indicator(truncated)
        full_val = full.iloc[t]
        part_val = partial.iloc[t]

        both_nan = pd.isna(full_val) and pd.isna(part_val)
        if both_nan:
            continue
        if pd.isna(full_val) != pd.isna(part_val):
            raise LeakageError(
                f"Indicator leakage at bar {t}: NaN-ness changes when future "
                f"bars are removed (full={full_val!r}, truncated={part_val!r})."
            )
        if not np.isclose(float(full_val), float(part_val), atol=atol, rtol=rtol):
            raise LeakageError(
                f"Indicator leakage at bar {t}: value changes when future bars "
                f"are removed (full={full_val!r}, truncated={part_val!r}). "
                "The indicator is using look-ahead information."
            )
