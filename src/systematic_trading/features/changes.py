"""Full-precision changes normalized by supplied uncertainty or scale."""

from __future__ import annotations

from numbers import Real
import numpy as np
import pandas as pd

from ._validation import _aligned, _validate_integral_parameter, finite_non_negative
from .transforms import _subtract
from .normalizations import _fraction
from .efficiency import _continuity_values, _efficiency_source


def _change_values(
    values,
    *,
    periods,
    change=None
):
    return _subtract(
        left=values,
        right=values.shift(periods=periods)
    ) if change is None else change


def _standardized_change_values(
    values,
    standard_errors,
    *,
    periods,
    covariance=None,
    variance_epsilon=0.0,
    change=None,
    finite_scale=False
):
    delta = _change_values(
        values=values,
        periods=periods,
        change=change
    )
    squared = standard_errors.pow(other=2)
    variance = squared + squared.shift(periods=periods)
    if covariance is not None:
        variance = variance - 2.0 * covariance
    scale = np.sqrt(variance + variance_epsilon)
    if finite_scale:
        scale = scale.where(cond=np.isfinite(scale))
    return delta, scale, _fraction(
        numerator=delta,
        denominator=scale.where(
            cond=scale > 0.0,
            other=np.nan
        )
    )


def standardized_change(
    values: pd.Series,
    standard_errors: pd.Series,
    *,
    periods=1,
    covariance=None,
    variance_epsilon=0.0,
    change=None
) -> pd.DataFrame:
    """Return float64 change, change_std and change_z using supplied uncertainties.

    Delta is values[t]-values[t-periods], or supplied change. The standard error
    is sqrt(s[t]**2+s[t-periods]**2-2*covariance[t]+variance_epsilon). None explicitly
    assumes zero cross-time covariance, not independent fitted states inferred
    from data. Supplied covariance is a finite scalar or matching Series (NaN
    propagates), must respect |cov| <= s[t]*s[t-periods] where available. These are
    cross-time covariances, not within-state level/drift covariance entries.

    Require positive integral periods, nonnegative standard errors and variance
    epsilon (in squared observation units). All Series must match index/order.
    Nonfinite observations become NaN; nonnumeric inputs raise. Zero scale gives
    NaN z. No imputation, alignment, fitting or future observations; caller-supplied
    estimates must already be available at t. Provided changes are reused without
    recomputing or verifying their formula. Inputs remain unchanged; output keeps
    every row. This propagation assumption is not a calibrated-probability claim.
    """
    _aligned(
        values,
        standard_errors,
        *(x for x in (covariance, change) if isinstance(x, pd.Series))
    )
    periods = _validate_integral_parameter(value=periods, name="periods")
    epsilon = finite_non_negative(
        value=variance_epsilon,
        field="variance_epsilon"
    )
    source, errors = [
        x.astype(dtype="float64").replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
        for x in (values, standard_errors)
    ]
    if (errors.dropna() < 0.0).any():
        raise ValueError("standard_errors must be nonnegative or NaN.")
    supplied = None
    if change is not None:
        _aligned(values, change)
        supplied = change.astype(dtype="float64").replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    cov = covariance
    if covariance is not None:
        if isinstance(covariance, pd.Series):
            cov = covariance.astype(dtype="float64")
            if np.isinf(cov.to_numpy()).any():
                raise ValueError("covariance must be finite or NaN.")
        elif (
            not isinstance(covariance, Real)
            or isinstance(covariance, (bool, np.bool_))
            or not np.isfinite(covariance)
        ):
            raise ValueError("covariance must be a finite scalar or matching Series.")
        if (abs(cov) > errors * errors.shift(periods=periods)).any():
            raise ValueError("covariance exceeds the standard-error product.")
    delta, scale, z = _standardized_change_values(
        values=source,
        standard_errors=errors,
        periods=periods,
        covariance=cov,
        variance_epsilon=epsilon,
        change=supplied,
        finite_scale=True
    )
    return pd.DataFrame(
        data={"change": delta, "change_std": scale, "change_z": z},
        index=values.index.copy(deep=True)
    ).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )


def _scaled_change_values(
    values,
    scale,
    *,
    periods,
    epsilon,
    change=None,
    contiguous_bars=None,
    finite_scale=False
):
    delta = _change_values(
        values=values,
        periods=periods,
        change=change
    )
    denominator = (scale + epsilon).replace(
        to_replace=0.0,
        value=np.nan
    )
    if finite_scale:
        denominator = denominator.where(cond=np.isfinite(denominator))
    result = _fraction(
        numerator=delta,
        denominator=denominator
    )
    if contiguous_bars is not None:
        result = result.where(cond=contiguous_bars >= periods + 1)
    return result.replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    ).astype(dtype="float64")


def scaled_change(
    values: pd.Series,
    scale: pd.Series,
    *,
    periods=1,
    epsilon=0.0,
    change=None,
    contiguous_bars=None
) -> pd.Series:
    """Return float64 positional change/(supplied scale+epsilon), named scaled_change.

    Scale is nonnegative and has observation units, epsilon uses those same units.
    Zero denominator or nonfinite arithmetic gives NaN. Require positive integral
    periods and identically indexed Series, including duplicate/unsorted labels.
    Supplied change is reused without computing/verifying the difference. Optional
    contiguous_bars masks counts below periods+1, never inferring gaps or time.
    Numeric observations may be missing; infinite/nonnumeric inputs raise. No log
    transform, scale fitting, horizon multiplication, clipping, filling or I/O.
    Inputs are unchanged and supplied scales must already be available at t.
    """
    _aligned(
        values,
        scale,
        *(x for x in (change, contiguous_bars) if x is not None)
    )
    periods = _validate_integral_parameter(value=periods, name="periods")
    epsilon = finite_non_negative(
        value=epsilon,
        field="epsilon"
    )
    source, denominator = [
        _efficiency_source(
            prices=x,
            field=name
        )
        for x, name in ((values, "values"), (scale, "scale"))
    ]
    if (denominator.dropna() < 0.0).any():
        raise ValueError("scale must be nonnegative or NaN.")
    supplied = None if change is None else _efficiency_source(
        prices=change,
        field="change"
    )
    result = _scaled_change_values(
        values=source,
        scale=denominator,
        periods=periods,
        epsilon=epsilon,
        change=supplied,
        contiguous_bars=_continuity_values(contiguous_bars=contiguous_bars),
        finite_scale=True
    )
    result.index = values.index.copy(deep=True)
    return result.rename(index="scaled_change")


__all__ = ["standardized_change", "scaled_change"]
