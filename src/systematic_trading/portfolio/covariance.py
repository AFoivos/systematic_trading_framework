"""Cross-asset covariance and volatility from supplied observations."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from ..features._validation import (
    non_negative_int,
    optional_min_periods,
    positive_float,
    positive_int,
)

_Missing = Literal["pairwise", "complete"]


def _covariance_values(
    returns: pd.DataFrame,
    *,
    ddof: int = 1,
    min_observations: int | None = None,
    missing: _Missing = "pairwise"
) -> pd.DataFrame:
    """Estimate covariance for an already selected window."""
    if min_observations is None and ddof == 1 and missing == "pairwise":
        return returns.cov()

    observations = returns.dropna(how="any") if missing == "complete" else returns
    required_count = max(
        ddof + 1,
        min_observations or 1
    )
    if len(observations) < required_count:
        return pd.DataFrame(
            data=np.nan,
            index=returns.columns,
            columns=returns.columns,
            dtype=float
        )

    if ddof == 1 or not observations.isna().to_numpy().any():
        return observations.cov(
            min_periods=required_count,
            ddof=ddof
        )

    sample_covariance = observations.cov(min_periods=required_count)
    observed = observations.notna().to_numpy(dtype=np.int64)
    pair_counts = observed.T @ observed
    supported = pair_counts >= required_count
    adjusted = sample_covariance.to_numpy(copy=True)
    adjusted[supported] *= (pair_counts[supported] - 1) / (
        pair_counts[supported] - ddof
    )
    adjusted[~supported] = np.nan
    if ddof == 0:
        adjusted[supported & (pair_counts == 1)] = 0.0
    return pd.DataFrame(
        data=adjusted,
        index=returns.columns,
        columns=returns.columns
    )


def _rolling_covariance_values(
    returns: pd.DataFrame,
    *,
    window: int,
    min_rows: int,
    step: int,
    lag: int = 0,
    ddof: int = 1,
    min_observations: int | None = None,
    missing: _Missing = "pairwise"
) -> dict[int, pd.DataFrame]:
    """Select each trailing positional window once and share the matrix estimate."""
    if min_rows > window:
        return {}

    first_position = lag + min_rows - 1
    covariances = {}
    for position in range(
        first_position,
        len(returns)
    ):
        if (position - first_position) % step != 0:
            continue
        stop = position - lag + 1
        start = max(
            0,
            stop - window
        )
        window_returns = returns.iloc[start:stop]
        covariances[position] = _covariance_values(
            returns=window_returns,
            ddof=ddof,
            min_observations=min_observations,
            missing=missing
        )
    return covariances


def _return_values(returns: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame.")
    if not returns.columns.is_unique:
        raise ValueError("returns must have unique asset columns.")
    if len(returns.select_dtypes(include=["complex"]).columns):
        raise ValueError("returns must be real-valued.")
    values = returns.astype(dtype=float)
    return values.where(cond=np.isfinite(values))


def covariance_matrix(
    returns: pd.DataFrame,
    *,
    ddof: int = 1,
    min_observations: int = 1,
    missing: _Missing = "pairwise"
) -> pd.DataFrame:
    """Estimate the covariance between each pair of supplied asset returns.

    Parameters
    ----------
    returns : pandas.DataFrame
        Rows are observations on a common caller-supplied grid. Columns are
        uniquely labeled assets. Nonfinite values are missing.
    ddof : int, default=1
        Use the denominator n - ddof, where n counts the eligible rows.
    min_observations : int, default=1
        Minimum eligible rows per estimate, in addition to n > ddof.
    missing : {"pairwise", "complete"}, default="pairwise"
        Use rows finite for the pair or rows finite for every asset.

    Returns
    -------
    pandas.DataFrame
        Covariance in squared return units for the supplied sampling period.
        Both axes follow the asset columns. Insufficient estimates are NaN.
        Pairwise estimates can produce a matrix that is not positive semidefinite.
    """
    ddof = non_negative_int(
        value=ddof,
        field="ddof"
    )
    min_observations = positive_int(
        value=min_observations,
        field="min_observations"
    )
    if missing not in ("pairwise", "complete"):
        raise ValueError("missing must be 'pairwise' or 'complete'.")

    return _covariance_values(
        returns=_return_values(returns=returns),
        ddof=ddof,
        min_observations=min_observations,
        missing=missing
    )


def rolling_covariance(
    returns: pd.DataFrame,
    *,
    window: int,
    min_periods: int | None = None,
    step: int = 1,
    lag: int = 0,
    ddof: int = 1,
    missing: _Missing = "pairwise"
) -> dict[int, pd.DataFrame]:
    """Estimate a covariance matrix at each selected decision position.

    Parameters
    ----------
    returns : pandas.DataFrame
        Asset returns in caller-supplied observation order.
    window : int
        Maximum trailing rows used per estimate.
    min_periods : int, optional
        Minimum trailing rows and minimum eligible observations per estimate.
        Defaults to window.
    step : int, default=1
        Space selected positions from the first possible position.
    lag : int, default=0
        At position t, the last included observation is t - lag.
    ddof : int, default=1
        Denominator adjustment passed to covariance_matrix.
    missing : {"pairwise", "complete"}, default="pairwise"
        Missing-observation rule passed to covariance_matrix.

    Returns
    -------
    dict[int, pandas.DataFrame]
        Matrices keyed by zero-based position starting at lag + min_periods - 1.
        Each matrix follows covariance_matrix conventions. Empty schedules
        return an empty dict. Index labels never affect the window.
    """
    window = positive_int(
        value=window,
        field="window"
    )
    minimum = optional_min_periods(
        min_periods=min_periods,
        window=window
    )
    step = positive_int(
        value=step,
        field="step"
    )
    lag = non_negative_int(
        value=lag,
        field="lag"
    )
    ddof = non_negative_int(
        value=ddof,
        field="ddof"
    )
    if missing not in ("pairwise", "complete"):
        raise ValueError("missing must be 'pairwise' or 'complete'.")

    return _rolling_covariance_values(
        returns=_return_values(returns=returns),
        window=window,
        min_rows=minimum,
        step=step,
        lag=lag,
        ddof=ddof,
        min_observations=minimum,
        missing=missing
    )


def _portfolio_variance_values(
    weights: np.ndarray,
    covariance: np.ndarray
) -> float:
    return float(weights @ covariance @ weights)


def portfolio_volatility(
    weights: pd.Series,
    covariance: pd.DataFrame,
    *,
    periods_per_year: float | None = None
) -> float:
    """Project supplied asset covariance onto a fixed weight vector.

    Parameters
    ----------
    weights : pandas.Series
        Finite, real, signed fractions, indexed by unique asset labels.
    covariance : pandas.DataFrame
        Finite, real, symmetric covariance matrix in squared return units.
        Its rows and columns must match the weight index in order.
    periods_per_year : float, optional
        Positive scaling factor. Under square-root-of-time scaling, multiply
        the per-period volatility by sqrt(periods_per_year).

    Returns
    -------
    float
        sqrt(w.T @ covariance @ w), with optional annualization. Raises
        ValueError for a nonfinite result or negative projected variance.
    """
    if not isinstance(weights, pd.Series) or not isinstance(covariance, pd.DataFrame):
        raise TypeError("weights must be a pandas Series and covariance a DataFrame.")
    assets = weights.index
    if assets.empty or not assets.is_unique:
        raise ValueError("weights must have nonempty, unique asset labels.")
    if not (assets.equals(other=covariance.index) and assets.equals(other=covariance.columns)):
        raise ValueError("covariance axes must match the weight index in order.")

    complex_weights = pd.api.types.is_complex_dtype(arr_or_dtype=weights.dtype)
    complex_columns = covariance.select_dtypes(include=["complex"]).columns
    if complex_weights or len(complex_columns):
        raise ValueError("weights and covariance must be real-valued.")
    weight_values = weights.to_numpy(
        dtype=float,
        na_value=np.nan
    )
    covariance_values = covariance.to_numpy(
        dtype=float,
        na_value=np.nan
    )
    if not np.isfinite(weight_values).all() or not np.isfinite(covariance_values).all():
        raise ValueError("weights and covariance must be finite.")
    if not np.array_equal(a1=covariance_values, a2=covariance_values.T):
        raise ValueError("covariance must be symmetric.")

    scale = 1.0
    if periods_per_year is not None:
        periods = positive_float(
            value=periods_per_year,
            field="periods_per_year"
        )
        scale = float(np.sqrt(periods))

    variance = _portfolio_variance_values(
        weights=weight_values,
        covariance=covariance_values
    )
    if not np.isfinite(variance) or variance < 0.0:
        raise ValueError("projected variance must be finite and nonnegative.")
    volatility = float(np.sqrt(variance)) * scale
    if not np.isfinite(volatility):
        raise ValueError("portfolio volatility must be finite.")
    return volatility
