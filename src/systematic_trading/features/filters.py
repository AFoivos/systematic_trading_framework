"""Recursive Ehlers filters with preserved initialization and missing-data state."""

from __future__ import annotations

from ._ehlers import _roofing_values

from numbers import Integral
import numpy as np
import pandas as pd
from ._validation import _aligned, _validate_integral_parameter as validate_int
from ._ehlers import EPSILON, as_float_array, compute_decycler
from ._ehlers import _supersmoother_values as _supersmoother_compute_supersmoother


def _kernel_decycler(
    *,
    _input_price_col,
    resolved_period
):
    return (compute_decycler(
        values=as_float_array(series=_input_price_col),
        period=resolved_period
    ),)


def decycler(
    prices: pd.Series,
    *,
    period: int = 60
) -> pd.Series:
    """Remove the recursive two-pole high-pass component from prices.

    Return float64 in price units, copying the first two finite prices. Later rows
    need three finite prices; invalid rows retain the zero-initialized internal
    state convention. The period counts supplied observations."""
    _aligned(prices)
    resolved_period = validate_int(
        value=period,
        name="period",
        minimum=3
    )
    result = _kernel_decycler(
        _input_price_col=prices,
        resolved_period=resolved_period
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="decycler"
    )


def _kernel_decycler_oscillator(
    *,
    _input_price_col,
    fast,
    slow
):
    values = as_float_array(series=_input_price_col)
    fast_decycler = compute_decycler(
        values=values,
        period=fast
    )
    slow_decycler = compute_decycler(
        values=values,
        period=slow
    )
    oscillator = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    valid = (
        np.isfinite(values)
        & (np.abs(values) > EPSILON)
        & np.isfinite(fast_decycler)
        & np.isfinite(slow_decycler)
    )
    oscillator[valid] = (
        100.0 * (fast_decycler[valid] - slow_decycler[valid]) / values[valid]
    )
    return (oscillator,)


def decycler_oscillator(
    prices: pd.Series,
    *,
    fast_period: int = 30,
    slow_period: int = 60
) -> pd.Series:
    """Return 100 * (fast decycler - slow decycler) / current price.

    Both recursive filters use observation-count periods and their original
    two-row initialization. Nonfinite filters or prices and near-zero prices
    produce NaN. Output is a float64 percentage of the supplied price."""
    _aligned(prices)
    fast = validate_int(
        value=fast_period,
        name="fast_period",
        minimum=3
    )
    slow = validate_int(
        value=slow_period,
        name="slow_period",
        minimum=3
    )
    if fast >= slow:
        raise ValueError("fast_period must be less than slow_period.")
    result = _kernel_decycler_oscillator(
        _input_price_col=prices,
        fast=fast,
        slow=slow
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="decycler_oscillator"
    )


def _roofing_filter_compute_roofing_filter(
    values: np.ndarray,
    *,
    high_pass_period: int,
    low_pass_period: int
) -> np.ndarray:
    return _roofing_values(
        values=values,
        high_pass_period=high_pass_period,
        low_pass_period=low_pass_period
    )


def _roofing_filter_validate_period(
    period: int,
    *,
    name: str
) -> None:
    if isinstance(period, bool) or not isinstance(period, Integral) or period <= 1:
        raise ValueError(f"{name} must be an integer greater than 1.")


def _kernel_roofing_filter(
    *,
    _input_price_col,
    high_pass_period,
    low_pass_period
):
    price = _input_price_col.astype(dtype=float).to_numpy()
    return (
        _roofing_filter_compute_roofing_filter(
            values=price,
            high_pass_period=high_pass_period,
            low_pass_period=low_pass_period
        ),
    )


def roofing_filter(
    prices: pd.Series,
    *,
    high_pass_period: int = 48,
    low_pass_period: int = 10
) -> pd.Series:
    """Apply a two-pole high-pass filter followed by a two-pole low-pass filter.

    Return float64 in price units. Both states start at zero; the first two
    outputs and any row whose three-price window is nonfinite are NaN. Invalid
    windows leave their state entries at zero rather than restarting the series."""
    _aligned(prices)
    _roofing_filter_validate_period(
        period=high_pass_period,
        name="high_pass_period"
    )
    _roofing_filter_validate_period(
        period=low_pass_period,
        name="low_pass_period"
    )
    if high_pass_period <= low_pass_period:
        raise ValueError("high_pass_period must be greater than low_pass_period.")
    result = _kernel_roofing_filter(
        _input_price_col=prices,
        high_pass_period=high_pass_period,
        low_pass_period=low_pass_period
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="roofing_filter"
    )


def _supersmoother_validate_period(period: int) -> None:
    if isinstance(period, bool) or not isinstance(period, Integral) or period <= 1:
        raise ValueError("period must be an integer greater than 1.")


def _kernel_supersmoother(
    *,
    _input_price_col,
    period
):
    return (
        _supersmoother_compute_supersmoother(
            values=_input_price_col.astype(dtype=float).to_numpy(),
            period=period
        ),
    )


def supersmoother(
    prices: pd.Series,
    *,
    period: int = 10
) -> pd.Series:
    """Apply the two-pole recursive SuperSmoother to supplied prices.

    Return float64 in price units. The first finite observation seeds the
    output at row zero. Later rows need two finite adjacent prices; missing
    outputs leave zero internal state entries, without interpolating prices."""
    _aligned(prices)
    _supersmoother_validate_period(period=period)
    result = _kernel_supersmoother(
        _input_price_col=prices,
        period=period
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="supersmoother"
    )
