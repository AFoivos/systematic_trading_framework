"""Stateless arithmetic and logical transforms on caller-supplied Series."""

from __future__ import annotations
from numbers import Real
from typing import Literal
import numpy as np
import pandas as pd
from ._validation import non_negative_int, _finite_real, clean_numeric


def _subtract(
    left: pd.Series,
    right: pd.Series
) -> pd.Series:
    return left - right


def compute_affine(
    series: pd.Series,
    *,
    scale: float = 1.0,
    offset: float = 0.0
) -> pd.Series:
    """Apply scale * value + offset to numeric observations; return float32. Nonfinite inputs become NaN; scale/offset must be finite real numbers."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    values = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    out = values * _finite_real(
        value=scale,
        field="scale"
    ) + _finite_real(
        value=offset,
        field="offset"
    )
    out.name = series.name
    return out.astype(dtype="float32")


def compute_difference(
    series: pd.Series,
    *,
    periods: int = 1
) -> pd.Series:
    """Subtract the observation periods rows earlier, preserving index and warm-up NaNs. Nonfinite/nonnumeric inputs become NaN; return float32. periods=0 is allowed."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_periods = non_negative_int(
        value=periods,
        field="periods"
    )
    source = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    out = _subtract(
        left=source,
        right=source.shift(periods=resolved_periods)
    )
    out.name = f"{series.name}_diff_{resolved_periods}"
    return out.astype(dtype="float32")


Comparison = Literal["gt", "ge", "lt", "le", "eq", "ne"]

Direction = Literal["up", "down"]


def compute_threshold_flag(
    series: pd.Series,
    *,
    threshold: float = 0.0,
    op: Comparison = "gt",
    use_abs: bool = False
) -> pd.Series:
    """Compare current observations using gt/ge/lt/le/eq/ne, optionally in absolute value. Return int8; missing or nonfinite observations produce zero."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    source = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    comparable = source.abs() if use_abs else source
    resolved_threshold = float(threshold)
    if op == "gt":
        mask = comparable > resolved_threshold
    elif op == "ge":
        mask = comparable >= resolved_threshold
    elif op == "lt":
        mask = comparable < resolved_threshold
    elif op == "le":
        mask = comparable <= resolved_threshold
    elif op == "eq":
        mask = comparable == resolved_threshold
    elif op == "ne":
        mask = comparable != resolved_threshold
    else:
        raise ValueError("op must be one of: gt, ge, lt, le, eq, ne.")
    return (source.notna() & mask).astype(dtype="int8")


def compute_rising_flag(
    series: pd.Series,
    *,
    periods: int = 1
) -> pd.Series:
    """Return int8 one when current value exceeds its periods-row lag. Require a positive Python int; missing/nonfinite current or prior values produce zero."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    if isinstance(periods, bool) or not isinstance(periods, int) or periods <= 0:
        raise ValueError("periods must be a positive integer.")
    source = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    lagged = source.shift(periods=int(periods))
    return (source.notna() & lagged.notna() & (source > lagged)).astype(dtype="int8")


def compute_between_flag(
    series: pd.Series,
    *,
    lower: float,
    upper: float,
    inclusive: Literal["both", "neither", "left", "right"] = "both"
) -> pd.Series:
    """Return int8 membership in the supplied interval with explicit boundary inclusion. Require lower <= upper; missing/nonfinite observations produce zero."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    low = float(lower)
    high = float(upper)
    if low > high:
        raise ValueError("lower must be <= upper.")
    source = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    return (source.notna() & source.between(
        left=low,
        right=high,
        inclusive=inclusive
    )).astype(dtype="int8")


def compute_crossing_flag(
    series: pd.Series,
    *,
    threshold: float = 0.0,
    direction: Direction = "up"
) -> pd.Series:
    """Return int8 crossings of a threshold using the current and previous observations. Up means previous <= threshold and current > threshold; down reverses inequalities. Missing pairs produce zero."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    source = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    previous = source.shift(periods=1)
    resolved_threshold = float(threshold)
    if direction == "up":
        mask = previous.le(other=resolved_threshold) & source.gt(other=resolved_threshold)
    elif direction == "down":
        mask = previous.ge(other=resolved_threshold) & source.lt(other=resolved_threshold)
    else:
        raise ValueError("direction must be 'up' or 'down'.")
    return (source.notna() & previous.notna() & mask).astype(dtype="int8")


def compute_lag(
    series: pd.Series,
    *,
    lag: int = 1
) -> pd.Series:
    """Lag supplied observations by a nonnegative row count, without sorting or dropping. Preserve the source dtype when pandas shift permits it; name includes the lag."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_lag = non_negative_int(
        value=lag,
        field="lag"
    )
    out = series.shift(periods=resolved_lag)
    out.name = f"{series.name}_lag_{resolved_lag}"
    return out


def compute_log(
    series: pd.Series,
    *,
    offset: float = 0.0,
    eps: float = 1e-12
) -> pd.Series:
    """Return log(value + offset) as float32 where value + offset > eps. Clean nonfinite inputs, require finite offset/eps and eps >= 0, and retain the full index."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_offset = _finite_real(
        value=offset,
        field="offset"
    )
    resolved_eps = _finite_real(
        value=eps,
        field="eps"
    )
    if resolved_eps < 0.0:
        raise ValueError("eps must be >= 0.")
    values = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    shifted = values + resolved_offset
    result = np.log(shifted.where(cond=shifted > resolved_eps))
    result.name = series.name
    return result.astype(dtype="float32")


def compute_product(
    left: pd.Series,
    right: pd.Series,
    *,
    scale: float = 1.0
) -> pd.Series:
    """Multiply supplied Series and finite scale using pandas label alignment. Clean nonnumeric/infinite inputs, preserve left name and return float32."""
    if not isinstance(left, pd.Series) or not isinstance(right, pd.Series):
        raise TypeError("left and right must be pandas Series.")
    if (
        isinstance(scale, bool)
        or not isinstance(scale, Real)
        or not np.isfinite(float(scale))
    ):
        raise ValueError("scale must be a finite number.")
    lhs = (
        pd.to_numeric(
            arg=left,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    rhs = (
        pd.to_numeric(
            arg=right,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    out = lhs * rhs * float(scale)
    out.name = left.name
    return out.astype(dtype="float32")


def compute_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
    *,
    eps: float = 1e-8,
    subtract: float = 0.0,
    denominator_offset: float = 0.0
) -> pd.Series:
    """Divide numerator by denominator + offset, then subtract the supplied scalar. Mask |denominator + offset| <= eps; use pandas label alignment, float32 and the numerator name."""
    if not isinstance(numerator, pd.Series):
        raise TypeError("numerator must be a pandas Series.")
    if not isinstance(denominator, pd.Series):
        raise TypeError("denominator must be a pandas Series.")
    denom = denominator.astype(dtype=float) + float(denominator_offset)
    out = numerator.astype(dtype=float) / denom.where(
        cond=denom.abs() > float(eps),
        other=np.nan
    ) - float(subtract)
    out.name = numerator.name
    return out.astype(dtype="float32")


def compute_reciprocal(
    series: pd.Series,
    *,
    eps: float = 1e-12,
    use_abs: bool = False
) -> pd.Series:
    """Return reciprocal as float32, masking absolute denominators <= eps. Clean nonfinite inputs, optionally use absolute values and retain the full index."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    source = (
        pd.to_numeric(
            arg=series,
            errors="coerce"
        )
        .astype(dtype=float)
        .replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    denominator = source.abs() if use_abs else source
    out = 1.0 / denominator.where(
        cond=denominator.abs() > float(eps),
        other=np.nan
    )
    out.name = f"{series.name}_reciprocal"
    return out.astype(dtype="float32")


def difference(
    series: pd.Series,
    reference: pd.Series | None = None,
    *,
    periods: int = 1
) -> pd.Series:
    """Return float32 current-minus-reference or a periods-row difference.

    With a reference, periods is ignored and pandas aligns labels. Otherwise use
    a nonnegative positional lag. Clean nonnumeric/infinite inputs to NaN and
    keep the resulting index, without filling or dropping observations.
    """
    if reference is None:
        return compute_difference(
            series=series,
            periods=periods
        )
    if not isinstance(series, pd.Series) or not isinstance(reference, pd.Series):
        raise TypeError("series and reference must be pandas Series.")
    return (
        _subtract(
            left=clean_numeric(series=series),
            right=clean_numeric(series=reference)
        )
        .astype(dtype="float32")
        .rename(index=f"{series.name}_minus_{reference.name}")
    )


affine = compute_affine
lag = compute_lag
log_transform = compute_log
product = compute_product
ratio = compute_ratio
reciprocal = compute_reciprocal
threshold_flag = compute_threshold_flag
rising_flag = compute_rising_flag
between_flag = compute_between_flag
crossing_flag = compute_crossing_flag


def cyclical_encoding(
    values: pd.Series,
    *,
    period: float
) -> pd.DataFrame:
    """Encode supplied values as float64 sin/cos with an explicit positive period.

    The angle is 2*pi*value/period, without modulo reduction or calendar policy.
    Nonnumeric or nonfinite observations produce NaN in both columns. Preserve
    the supplied Series index and do not modify input values. Period must be a
    finite positive real number; hour/day extraction belongs to the caller.
    """
    if not isinstance(values, pd.Series):
        raise TypeError("values must be a pandas Series.")
    source = clean_numeric(series=values)
    resolved = _finite_real(
        value=period,
        field="period"
    )
    if resolved <= 0:
        raise ValueError("period must be positive.")
    angle = 2.0 * np.pi * source / resolved
    return pd.DataFrame(
        data={"sin": np.sin(angle), "cos": np.cos(angle)},
        index=source.index
    )
