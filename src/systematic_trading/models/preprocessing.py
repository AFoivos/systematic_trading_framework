"""Train-fitted scaling and fixed-state transforms."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features._validation import non_negative_int, positive_float
from ..targets._common import _numeric_series
from .linear import _feature_frame


@dataclass(frozen=True)
class Standardizer:
    """Immutable training feature moments in the original feature order."""

    feature_names: tuple[Hashable, ...]
    centers: tuple[float, ...]
    scales: tuple[float, ...]


def _column_moments(
    values: np.ndarray,
    *,
    ddof: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    centers = np.nanmean(
        a=values,
        axis=0
    )
    scales = np.nanstd(
        a=values,
        axis=0,
        ddof=ddof
    )
    return centers, scales


def _standardize_values(
    values: np.ndarray,
    *,
    center: np.ndarray | float,
    scale: np.ndarray | float
) -> np.ndarray:
    return (values - center) / scale


def _reverse_standardization(
    values: np.ndarray,
    *,
    center: np.ndarray | float,
    scale: np.ndarray | float
) -> np.ndarray:
    return values * scale + center


def fit_standardizer(
    X_train: pd.DataFrame,
    *,
    ddof: int = 0
) -> Standardizer:
    """Fit per-column mean and standard deviation on supplied training rows.

    Parameters
    ----------
    X_train : pandas.DataFrame
        Finite training features with unique column labels.
    ddof : int, default=0
        Degrees of freedom subtracted from the count. Must be smaller
        than the number of training rows.

    Returns
    -------
    Standardizer
        Frozen feature moments. A constant column has scale one, so its
        training values transform to zero. The caller supplies the split.
    """
    degrees = non_negative_int(
        value=ddof,
        field="ddof"
    )
    values = _feature_frame(frame=X_train)
    if values.shape[0] <= degrees or values.shape[1] == 0:
        raise ValueError("training must contain features and more rows than ddof.")
    if not np.isfinite(values).all():
        raise ValueError("training features must be finite.")
    centers, scales = _column_moments(
        values=values,
        ddof=degrees
    )
    if not np.isfinite(centers).all() or not np.isfinite(scales).all():
        raise ValueError("fitted moments must be finite.")
    scales[scales == 0.0] = 1.0
    return Standardizer(
        feature_names=tuple(X_train.columns),
        centers=tuple(float(center) for center in centers),
        scales=tuple(float(scale) for scale in scales)
    )


def transform_standardized(
    X: pd.DataFrame,
    fitted: Standardizer,
    *,
    inverse: bool = False
) -> pd.DataFrame:
    """Apply or invert a supplied training fit without estimating new moments.

    Parameters
    ----------
    X : pandas.DataFrame
        Features in the same order as the fitted state. NaNs are preserved.
    fitted : Standardizer
        State produced by fit_standardizer on training features.
    inverse : bool, default=False
        Restore the original units when True.

    Returns
    -------
    pandas.DataFrame
        Transformed values on the original index and columns.
    """
    if not isinstance(fitted, Standardizer):
        raise TypeError("fitted must be a Standardizer.")
    if not isinstance(inverse, bool):
        raise TypeError("inverse must be a bool.")
    values = _feature_frame(frame=X)
    if tuple(X.columns) != fitted.feature_names:
        raise ValueError("feature labels and order must match the fit.")
    centers = np.asarray(
        a=fitted.centers,
        dtype=float
    )
    scales = np.asarray(
        a=fitted.scales,
        dtype=float
    )
    expected = (values.shape[1],)
    if centers.shape != expected or scales.shape != expected:
        raise ValueError("fitted moments must match the feature count.")
    if (
        not np.isfinite(centers).all()
        or not np.isfinite(scales).all()
        or (scales <= 0.0).any()
    ):
        raise ValueError("fitted centers must be finite and scales finite and positive.")
    if np.isinf(values).any():
        raise ValueError("features may be finite or NaN.")
    operation = _reverse_standardization if inverse else _standardize_values
    transformed = operation(
        values=values,
        center=centers,
        scale=scales
    )
    if np.isinf(transformed).any():
        raise ValueError("transformed features overflowed.")
    return pd.DataFrame(
        data=transformed,
        index=X.index,
        columns=X.columns
    )


def _forecast_scale_values(values: pd.Series) -> float:
    return float(values.std(ddof=1)) if len(values) >= 2 else np.nan


def _forecast_sigmoid_values(
    forecasts: np.ndarray,
    *,
    scale: float
) -> np.ndarray:
    logits = np.clip(
        a=forecasts / scale,
        a_min=-25.0,
        a_max=25.0
    )
    return 1.0 / (1.0 + np.exp(-logits))


def fit_forecast_scale(train_target: pd.Series) -> float:
    """Return the sample standard deviation of supplied finite training targets.

    Parameters
    ----------
    train_target : pandas.Series
        At least two finite training targets with positive sample deviation.

    Returns
    -------
    float
        Positive scale in the units of the training target.
    """
    values = _numeric_series(
        values=train_target,
        name="train_target"
    )
    if not np.isfinite(values).all():
        raise ValueError("training targets must be finite.")
    scale = _forecast_scale_values(values=values)
    return positive_float(
        value=scale,
        field="fitted scale"
    )


def forecast_probability(
    forecasts: pd.Series,
    *,
    scale: float
) -> pd.Series:
    """Apply a fixed sigmoid to forecasts divided by a supplied positive scale.

    Parameters
    ----------
    forecasts : pandas.Series
        Finite forecasts or NaNs. Each scaled forecast is clipped at ±25.
    scale : float
        Positive scale in the units of the forecast.

    Returns
    -------
    pandas.Series
        Monotone sigmoid scores on the original index with NaNs preserved.
        The scores carry no probability calibration.
    """
    denominator = positive_float(
        value=scale,
        field="scale"
    )
    values = _numeric_series(
        values=forecasts,
        name="forecasts"
    )
    if np.isinf(values).any():
        raise ValueError("forecasts may be finite or NaN.")
    probabilities = _forecast_sigmoid_values(
        forecasts=values.to_numpy(dtype=float),
        scale=denominator
    )
    return pd.Series(
        data=probabilities,
        index=values.index,
        name="probability"
    )
