"""Timezone conversion, clock intervals and positional elapsed durations."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd


def _convert_index(
    index,
    *,
    timezone,
    naive_timezone=None,
    ambiguous="raise",
    nonexistent="raise"
):
    parsed = pd.DatetimeIndex(
        data=pd.to_datetime(
            arg=index,
            errors="raise"
        )
    )
    was_naive = parsed.tz is None
    return (
        convert_timezone(
            index=parsed,
            timezone=timezone,
            naive_timezone=naive_timezone,
            ambiguous=ambiguous,
            nonexistent=nonexistent
        ),
        was_naive,
    )


def convert_timezone(
    index: pd.DatetimeIndex,
    *,
    timezone,
    naive_timezone=None,
    ambiguous="raise",
    nonexistent="raise"
) -> pd.DatetimeIndex:
    """Return timestamps in ``timezone``, preserving order, name and storage unit.

    Naive timestamps require an explicit ``naive_timezone``. Localization uses
    pandas' ``ambiguous`` and ``nonexistent`` DST policies (both raise by default).
    Aware timestamps retain their instants. No sorting or missing-value repair
    occurs; NaT remains NaT. The supplied index is never modified.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a DatetimeIndex.")
    if timezone is None:
        raise ValueError("timezone must be explicit.")
    localized = index
    if index.tz is None:
        if naive_timezone is None:
            raise ValueError("naive timestamps require naive_timezone.")
        localized = index.tz_localize(
            tz=naive_timezone,
            ambiguous=ambiguous,
            nonexistent=nonexistent
        )
    return localized.tz_convert(tz=timezone).copy(deep=True)


def _restore_utc_index(
    index,
    *,
    tz_naive
):
    converted = convert_timezone(
        index=index,
        timezone="UTC"
    )
    return converted.tz_localize(tz=None) if tz_naive else converted


def _elapsed_values(
    target,
    reference
):
    if len(target) != len(reference):
        raise ValueError("target_index and reference_index must have equal lengths.")
    if (target.tz is None) != (reference.tz is None):
        raise ValueError("timestamps must both be naive or both timezone-aware.")
    return pd.Series(
        data=target,
        index=pd.RangeIndex(start=len(target))
    ) - pd.Series(
        data=reference,
        index=pd.RangeIndex(start=len(reference))
    )


def _duration_values(
    elapsed,
    *,
    unit
):
    seconds_per_unit = {
        "seconds": 1.0,
        "minutes": 60.0,
        "hours": 3600.0,
        "days": 86400.0,
    }
    if unit not in seconds_per_unit:
        raise ValueError("unit must be seconds, minutes, hours or days.")
    return elapsed.dt.total_seconds().to_numpy(dtype=float) / seconds_per_unit[unit]


def elapsed_time(
    target_index: pd.DatetimeIndex,
    reference_index: pd.DatetimeIndex,
    *,
    unit="minutes"
) -> pd.Series:
    """Return float64 target-minus-reference durations, paired by position.

    Both DatetimeIndex inputs must have equal lengths and compatible timezone
    awareness. Aware inputs may use different zones; durations measure actual
    elapsed time, including DST transitions. NaT pairs yield NaN, negative
    durations remain negative. Supported units are seconds, minutes, hours and
    days. Output retains the target index, including order and duplicates.
    """
    if not isinstance(target_index, pd.DatetimeIndex) or not isinstance(reference_index, pd.DatetimeIndex):
        raise TypeError("target_index and reference_index must be DatetimeIndex objects.")
    elapsed = _elapsed_values(
        target=target_index,
        reference=reference_index
    )
    return pd.Series(
        data=_duration_values(
            elapsed=elapsed,
            unit=unit
        ),
        index=target_index.copy(deep=True),
        name="elapsed_time",
        dtype="float64"
    )


def _interval_mask(
    values,
    *,
    start,
    end
):
    values = np.asarray(a=values)
    if start == end:
        return np.isfinite(values)
    if start < end:
        return (values >= start) & (values < end)
    return (values >= start) | (values < end)


def hour_interval_mask(
    index: pd.DatetimeIndex,
    *,
    start_hour: int,
    end_hour: int
) -> pd.Series:
    """Return bool membership in a half-open interval on the supplied local clock.

    Start is an integer in 0..23 and end in 0..24. Intervals can wrap midnight;
    equal bounds select the full day. NaT is always inactive. No timezone
    conversion or session/calendar policy is inferred.
    """
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("index must be a DatetimeIndex.")
    for name, value, upper in (
        ("start_hour", start_hour, 23),
        ("end_hour", end_hour, 24),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or not 0 <= value <= upper
        ):
            raise ValueError(f"{name} must be an integer in 0..{upper}.")
    return pd.Series(
        data=_interval_mask(
            values=index.hour,
            start=start_hour,
            end=end_hour
        ),
        index=index.copy(deep=True),
        name="hour_interval_mask",
        dtype=bool
    )


__all__ = ["convert_timezone", "elapsed_time", "hour_interval_mask"]


def _adjacent_elapsed_minutes(
    index,
    *,
    first_value=np.nan,
    unit=None,
    wrap_int64=False
):
    """Measure adjacent instants once; explicit storage arithmetic supports adapters.

    Default differences use Python integer subtraction before float conversion,
    avoiding int64 overflow for widely separated timestamps. Temporary adapters
    can explicitly request historical int64 wrapping and a storage-unit override.
    Initialization is supplied; no previous timestamp or sampling grid is inferred.
    """
    storage_unit = index.unit if unit is None else unit
    divisor = {"ns": 60_000_000_000.0, "us": 60_000_000.0, "ms": 60_000.0, "s": 60.0}[
        storage_unit
    ]
    elapsed = np.full(
        shape=len(index),
        fill_value=first_value,
        dtype=np.float64
    )
    if len(index) > 1:
        ticks = index.asi8
        differences = (
            np.diff(a=ticks).astype(dtype=np.float64)
            if wrap_int64
            else np.fromiter(
                (int(b) - int(a) for a, b in zip(
                    ticks[:-1],
                    ticks[1:]
                )),
                dtype=np.float64,
                count=len(index) - 1
            )
        )
        elapsed[1:] = differences / divisor
    return elapsed
