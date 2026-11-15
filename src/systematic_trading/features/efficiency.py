"""Trailing price-path efficiency with caller-supplied optional continuity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import _rolling
from ._validation import (
    _aligned,
    positive_int,
    positive_float,
    _validate_boolean_parameter,
)


def _path_efficiency_components(
    values,
    steps,
    *,
    window,
    min_periods,
    epsilon,
    denominator_policy,
    clip,
    contiguous_bars=None
):
    """Own full-precision displacement/path arithmetic for both public variants."""
    change = values - values.shift(periods=window)
    if steps is None:
        steps = values.diff().abs()
    path = _rolling.rolling_values(
        series=steps,
        statistic="sum",
        window=window,
        min_periods=min_periods
    )
    if denominator_policy == "floor":
        denominator = path.clip(lower=epsilon)
    elif denominator_policy == "add":
        denominator = path + epsilon
    elif denominator_policy == "mask":
        denominator = path.where(cond=path > float(epsilon))
    else:
        raise ValueError("denominator_policy must be floor, add or mask.")
    unsigned = change.abs() / denominator
    if clip:
        unsigned = unsigned.clip(
            lower=0.0,
            upper=1.0
        )
    if contiguous_bars is not None:
        unsigned = unsigned.where(cond=contiguous_bars >= window + 1)
    signed = np.sign(change) * unsigned
    if clip:
        signed = signed.clip(
            lower=-1.0,
            upper=1.0
        )
    return unsigned, signed


def _efficiency_values(
    source: pd.Series,
    *,
    window: int,
    epsilon: float,
    contiguous_bars: pd.Series | None = None,
    denominator_policy="floor",
    absolute_changes=None
) -> tuple[pd.Series, pd.Series]:
    return _path_efficiency_components(
        values=source,
        steps=absolute_changes,
        window=window,
        min_periods=window,
        epsilon=epsilon,
        denominator_policy=denominator_policy,
        clip=True,
        contiguous_bars=contiguous_bars
    )


def _efficiency_source(
    prices: pd.Series,
    *,
    field: str
) -> pd.Series:
    source = pd.to_numeric(
        arg=prices,
        errors="coerce"
    ).astype(dtype="float64")
    invalid = source.isna() & ~prices.isna()
    if bool(invalid.any()) or bool(np.isinf(source.to_numpy(dtype=float)).any()):
        raise ValueError(f"{field} must contain only finite numeric values or NaN.")
    return source


def efficiency_ratio(
    prices: pd.Series,
    *,
    window: int,
    epsilon: float = 1e-12,
    signed: bool = False,
    contiguous_bars: pd.Series | None = None,
    denominator_policy="floor",
    absolute_changes: pd.Series | None = None
) -> pd.Series:
    """Return float64 trailing displacement/path efficiency on the supplied index.

    Divide abs(price[t]-price[t-window]) by the complete trailing absolute path,
    floored at positive epsilon by default; denominator_policy="add" uses
    path + epsilon. Optional absolute_changes supplies matching nonnegative
    one-step path increments, reused without recomputing/verifying differences.
    Flat paths give zero. signed=True applies the
    endpoint-change sign. window counts observations, with window+1 observations
    needed for the first estimate. Missing prices remain missing; nonnumeric or
    infinite prices raise. No timestamp grid, calendar or automatic gap reset is
    required: ordinary, unsorted and duplicate indices are preserved.

    Optional contiguous_bars is an identically indexed Series of finite
    nonnegative integer counts or NaN, supplied by the caller. It masks estimates
    below window+1 (NaN counts also mask). Counters are never inferred or
    recomputed here. Inputs are never modified and no future values are read.
    """
    _aligned(prices, *(x for x in (contiguous_bars, absolute_changes) if x is not None))
    if denominator_policy not in {"floor", "add"}:
        raise ValueError("denominator_policy must be floor or add.")
    window = positive_int(
        value=window,
        field="window"
    )
    epsilon = positive_float(
        value=epsilon,
        field="epsilon"
    )
    _validate_boolean_parameter(value=signed, name="signed")
    continuity = _continuity_values(contiguous_bars=contiguous_bars)
    steps = None
    if absolute_changes is not None:
        steps = _efficiency_source(
            prices=absolute_changes,
            field="absolute_changes"
        )
        if (steps.dropna() < 0.0).any():
            raise ValueError("absolute_changes must be nonnegative or NaN.")
    source = _efficiency_source(
        prices=prices,
        field="prices"
    )
    unsigned, signed_values = _efficiency_values(
        source=source,
        window=window,
        epsilon=epsilon,
        contiguous_bars=continuity,
        denominator_policy=denominator_policy,
        absolute_changes=steps
    )
    result = signed_values if signed else unsigned
    return result.rename(index=f"{'signed_' if signed else ''}efficiency_ratio_{window}")


def _continuity_values(contiguous_bars):
    if contiguous_bars is None:
        return None
    continuity = contiguous_bars.astype(dtype=float)
    present = continuity.dropna()
    if (
        not np.isfinite(present).all()
        or (present < 0).any()
        or (present % 1 != 0).any()
    ):
        raise ValueError("contiguous_bars must contain nonnegative integer counts or NaN.")
    return continuity
