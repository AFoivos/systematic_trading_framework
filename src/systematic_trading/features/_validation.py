"""Numeric validation shared by causal feature calculations."""

from __future__ import annotations
from numbers import Integral, Real
from typing import Any
import numpy as np
import pandas as pd


def positive_int(
    value: Any,
    *,
    field: str
) -> int:
    """Validate a strictly positive Python int; reject bool and identify the failing field."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer.")

    return int(value)


def non_negative_int(
    value: Any,
    *,
    field: str
) -> int:
    """Validate a nonnegative Python int; reject bool and identify the failing field."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be an integer >= 0.")

    return int(value)


def probability(
    value: Any,
    *,
    field: str
) -> float:
    """Return a float in [0, 1]; reject bool, nonnumeric values and out-of-range values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be in [0, 1].")
    out = float(value)
    if not 0.0 <= out <= 1.0:
        raise ValueError(f"{field} must be in [0, 1].")

    return out


def clean_numeric(series: pd.Series) -> pd.Series:
    return (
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


def optional_min_periods(
    min_periods: int | None,
    *,
    window: int
) -> int:
    if min_periods is None:
        return window
    resolved = positive_int(
        value=min_periods,
        field="min_periods"
    )
    if resolved > window:
        raise ValueError("min_periods must be <= window.")
    return resolved


def positive_float(
    value: float,
    *,
    field: str
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a positive finite number.")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{field} must be a positive finite number.")

    return resolved


def finite_non_negative(
    value: float,
    *,
    field: str
) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number >= 0.")
    resolved = float(value)
    if not np.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{field} must be a finite number >= 0.")

    return resolved


def _finite_real(
    value: float,
    *,
    field: str
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
    ):
        raise ValueError(f"{field} must be a finite number.")

    return float(value)


def _validate_integral_parameter(
    value: int,
    *,
    name: str,
    minimum: int = 1
) -> int:
    """
    Return a validated integer at or above minimum. Reject booleans, non-integral
    values, and values below the bound.

    Parameters
    ----------
    value : int
        Value to validate or convert under the bounds declared by this helper.
    name : str
        Setting name included in lookup results or validation errors.
    minimum : int
        Inclusive lower bound for the validated value. Default: ``1``.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")

    return int(value)


def _validate_real_parameter(
    value: float,
    *,
    name: str,
    minimum: float | None = None,
    maximum: float | None = None
) -> float:
    """
    Return a finite float within any supplied inclusive bounds. Reject booleans, non-
    numeric values, and non-finite input.

    Parameters
    ----------
    value : float
        Value to validate or convert under the bounds declared by this helper.
    name : str
        Setting name included in lookup results or validation errors.
    minimum : float | None
        Inclusive lower bound for the validated value. Default: ``null``.
    maximum : float | None
        Inclusive upper bound for the validated value. Default: ``null``.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number.")

    resolved = float(value)
    if minimum is not None and resolved < minimum:
        raise ValueError(f"{name} must be greater than or equal to {minimum}.")

    if maximum is not None and resolved > maximum:
        raise ValueError(f"{name} must be less than or equal to {maximum}.")

    return resolved


def _validate_boolean_parameter(
    value: bool,
    *,
    name: str
) -> bool:
    """
    Return the supplied boolean, raising ValueError for other types.

    Parameters
    ----------
    value : bool
        Value to validate or convert under the bounds declared by this helper.
    name : str
        Setting name included in lookup results or validation errors.
    """
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean.")

    return value


def _aligned(*series: pd.Series) -> None:
    if not all(isinstance(s, pd.Series) for s in series):
        raise TypeError("inputs must be pandas Series.")

    if any(not s.index.equals(other=series[0].index) for s in series[1:]):
        raise ValueError("inputs must have identical indices in the same order.")
