"""Volatility targeting and stop-distance sizing arithmetic."""

from __future__ import annotations

from numbers import Real
from typing import TypeVar

import numpy as np
import pandas as pd

from ..features._validation import finite_non_negative

_ExposureInput = TypeVar(
    "_ExposureInput",
    float,
    pd.Series
)


def _exposure_ratio(
    budget: float,
    denominator: _ExposureInput
) -> _ExposureInput:
    return budget / denominator


def _sized_exposure(
    denominator: _ExposureInput,
    *,
    budget: float,
    max_leverage: float | None
) -> _ExposureInput:
    if max_leverage is not None:
        max_leverage = finite_non_negative(
            value=max_leverage,
            field="max_leverage"
        )

    if isinstance(denominator, pd.Series):
        if pd.api.types.is_complex_dtype(arr_or_dtype=denominator.dtype):
            raise ValueError("denominator must be real-valued.")
        values = denominator.astype(dtype=float)
        valid = np.isfinite(values) & (values > 0.0)
        with np.errstate(over="ignore"):
            exposure = _exposure_ratio(
                budget=budget,
                denominator=values.where(cond=valid)
            )
        if max_leverage is not None:
            exposure = exposure.clip(upper=max_leverage)
        return exposure.where(cond=np.isfinite(exposure))

    if isinstance(denominator, bool) or not isinstance(denominator, Real):
        raise TypeError("denominator must be a real number or a pandas Series.")
    value = float(denominator)
    if not np.isfinite(value) or value <= 0.0:
        return np.nan

    exposure = _exposure_ratio(
        budget=budget,
        denominator=value
    )
    if max_leverage is not None:
        exposure = min(
            exposure,
            max_leverage
        )
    return exposure if np.isfinite(exposure) else np.nan


def volatility_target_leverage(
    volatility: _ExposureInput,
    *,
    target_volatility: float,
    max_leverage: float | None = None
) -> _ExposureInput:
    """Size a unit exposure to a volatility target.

    Parameters
    ----------
    volatility : float or pandas.Series
        Volatility already available at each sizing decision.
    target_volatility : float
        Finite nonnegative target in the same units and horizon as volatility.
    max_leverage : float, optional
        Finite nonnegative cap on the resulting leverage.

    Returns
    -------
    float or pandas.Series
        Target volatility divided by supplied volatility, with optional cap.
        Nonpositive or nonfinite volatility and uncapped overflow yield NaN.
        Series retain their index and name.
    """
    budget = finite_non_negative(
        value=target_volatility,
        field="target_volatility"
    )
    return _sized_exposure(
        denominator=volatility,
        budget=budget,
        max_leverage=max_leverage
    )


def risk_budget_exposure(
    stop_distance: _ExposureInput,
    *,
    risk_budget: float,
    max_leverage: float | None = None
) -> _ExposureInput:
    """Convert the supplied stop distance and risk budget to gross exposure.

    Parameters
    ----------
    stop_distance : float or pandas.Series
        Absolute stop distance as a fraction of entry price, available at
        the sizing decision.
    risk_budget : float
        Finite nonnegative fraction of equity allocated to loss at the stop.
    max_leverage : float, optional
        Finite nonnegative cap on the resulting exposure.

    Returns
    -------
    float or pandas.Series
        Risk budget divided by stop distance, in units of equity. Nonpositive
        or nonfinite distances and uncapped overflow yield NaN. Series retain
        their index and name. Actual losses depend on execution and costs.
    """
    budget = finite_non_negative(
        value=risk_budget,
        field="risk_budget"
    )
    return _sized_exposure(
        denominator=stop_distance,
        budget=budget,
        max_leverage=max_leverage
    )
