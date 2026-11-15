"""Elapsed timestamp measurements against a caller-supplied sampling interval."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from .time import _adjacent_elapsed_minutes


@dataclass(frozen=True)
class GapDiagnostics:
    """Numerical intervals and counters; no market calendar or quality verdict.

    The first elapsed/missing values are NaN. is_gap compares elapsed time with
    the caller's expected interval plus tolerance. post_gap_age starts at zero
    and contiguous_bars at one; both restart on that comparison's True rows.
    Frozen bindings do not make the contained pandas Series immutable.
    """

    elapsed_minutes: pd.Series
    elapsed_bars: pd.Series
    missing_minutes: pd.Series
    is_gap: pd.Series
    post_gap_age: pd.Series
    contiguous_bars: pd.Series


def _gap_measurements(
    index,
    elapsed,
    *,
    expected_bar_minutes,
    tolerance_minutes
):
    from ..features.events import _bars_since_values

    elapsed_series = pd.Series(
        data=elapsed,
        index=index,
        dtype="float64"
    )
    is_gap = elapsed_series > expected_bar_minutes + tolerance_minutes
    resets = is_gap.to_numpy(
        dtype=bool,
        copy=True
    )
    if len(resets):
        resets[0] = True
    age = _bars_since_values(
        resets,
        include_current=True
    ).astype(dtype="int64")
    return GapDiagnostics(
        elapsed_minutes=elapsed_series,
        elapsed_bars=(elapsed_series / expected_bar_minutes).astype(dtype="float64"),
        missing_minutes=(elapsed_series - expected_bar_minutes).clip(lower=0.0),
        is_gap=is_gap.astype(dtype=bool),
        post_gap_age=pd.Series(
            data=age,
            index=index,
            dtype="int64"
        ),
        contiguous_bars=pd.Series(
            data=age + 1,
            index=index,
            dtype="int64"
        )
    )


def validate_bar_minutes(value: object) -> float:
    """Return a finite positive duration in minutes for numerical calculations."""
    return _positive_minutes(
        value=value,
        field="bar_minutes"
    )


def _positive_minutes(
    value: object,
    *,
    field: str
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number > 0.")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{field} must be a finite number > 0.")
    return resolved


def _validate_index(index: pd.DatetimeIndex) -> None:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a pandas DatetimeIndex.")
    if index.hasnans:
        raise ValueError("index must not contain NaT.")
    if not index.is_unique:
        raise ValueError("index must contain unique timestamps.")
    if not index.is_monotonic_increasing:
        raise ValueError("index must be monotonic increasing.")


def gap_diagnostics(
    index: pd.DatetimeIndex,
    *,
    expected_bar_minutes: float,
    tolerance_minutes: float = 0.0
) -> GapDiagnostics:
    """Measure elapsed intervals and continuity against explicit numerical inputs.

    Require a unique increasing DatetimeIndex without NaT for this chronological
    calculation. Never sort, deduplicate, fill or change the index. Durations
    measure actual elapsed time across DST for ns/us/ms/s timestamp storage.
    expected_bar_minutes must be finite/positive; tolerance_minutes finite and
    nonnegative. is_gap means elapsed > expected_bar_minutes+tolerance_minutes.
    missing_minutes is max(elapsed-expected_bar_minutes, 0), independently of
    tolerance. The first elapsed_minutes, elapsed_bars and missing_minutes are
    NaN because no prior timestamp exists; first is_gap is False, counters 0/1.
    Empty inputs yield empty typed Series. No weekend, exchange-calendar, gap
    severity, eligibility or data-quality interpretation is inferred.
    """
    _validate_index(index=index)
    bar = _positive_minutes(
        value=expected_bar_minutes,
        field="expected_bar_minutes"
    )
    if (
        isinstance(tolerance_minutes, bool)
        or not isinstance(tolerance_minutes, Real)
        or not np.isfinite(float(tolerance_minutes))
        or tolerance_minutes < 0
    ):
        raise ValueError("tolerance_minutes must be a finite number >= 0.")
    elapsed = _adjacent_elapsed_minutes(index=index)
    return _gap_measurements(
        index=index,
        elapsed=elapsed,
        expected_bar_minutes=bar,
        tolerance_minutes=float(tolerance_minutes)
    )
