"""Extrema made available only at their positional confirmation observation."""

from __future__ import annotations

import pandas as pd
from ._validation import _aligned, positive_int


def _confirmed_extrema_values(
    high: pd.Series,
    low: pd.Series,
    *,
    left_bars: int,
    right_bars: int,
    strict: bool
) -> pd.DataFrame:
    candidate_high = high.shift(periods=right_bars)
    candidate_low = low.shift(periods=right_bars)
    high_event = candidate_high.notna()
    low_event = candidate_low.notna()
    compare_high = pd.Series.gt if strict else pd.Series.ge
    compare_low = pd.Series.lt if strict else pd.Series.le
    for offset in range(
        1,
        left_bars + 1
    ):
        high_event &= compare_high(
            candidate_high,
            high.shift(periods=right_bars + offset)
        )
        low_event &= compare_low(
            candidate_low,
            low.shift(periods=right_bars + offset)
        )
    for offset in range(right_bars):
        high_event &= compare_high(
            candidate_high,
            high.shift(periods=offset)
        )
        low_event &= compare_low(
            candidate_low,
            low.shift(periods=offset)
        )
    return pd.DataFrame(
        data={
            "high_event": high_event.astype(dtype="int8"),
            "low_event": low_event.astype(dtype="int8"),
            "high_price": candidate_high.where(cond=high_event).astype(dtype=float),
            "low_price": candidate_low.where(cond=low_event).astype(dtype=float),
        },
        index=high.index
    )


def confirmed_extrema(
    high: pd.Series,
    low: pd.Series | None = None,
    *,
    left_bars: int = 3,
    right_bars: int = 3,
    strict: bool = True
) -> pd.DataFrame:
    """Return high_event, low_event, high_price and low_price at confirmation time.

    At t, compare candidate t-right_bars with its left_bars older observations
    and right_bars subsequently observed values through t. Only nonnegative
    shifts are used. Flags are int8 (zero during warm-up); event prices are
    float64 with NaN where no pivot is confirmed. Strict comparisons reject ties;
    non-strict comparisons include them. Missing comparisons cannot confirm a
    pivot. Inputs are numeric Series, with matching indices; no data is filled.
    """
    low = high if low is None else low
    _aligned(high, low)
    left_bars = positive_int(
        value=left_bars,
        field="left_bars"
    )
    right_bars = positive_int(
        value=right_bars,
        field="right_bars"
    )
    if not isinstance(strict, bool):
        raise TypeError("strict must be boolean.")
    return _confirmed_extrema_values(
        high=high.astype(dtype=float),
        low=low.astype(dtype=float),
        left_bars=left_bars,
        right_bars=right_bars,
        strict=strict
    )
