"""Functional ridge fitting and linear prediction from explicit supplied samples."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Literal

import numpy as np
import pandas as pd

from ..features._validation import finite_non_negative, _validate_boolean_parameter


@dataclass(frozen=True)
class LinearFit:
    """Immutable fitted values: coefficients follow feature_names exactly.

    Tuples contain independent float64-derived values, without writable array
    aliases. training_rows records rows actually used after the explicit missing
    policy. alpha and fit_intercept record the numerical fit parameters. No
    training data, hidden model instance or mutable learned state is retained.
    """

    coefficients: tuple[float, ...]
    intercept: float
    feature_names: tuple[Hashable, ...]
    training_rows: int
    alpha: float
    fit_intercept: bool


def _linear_design_values(
    x,
    *,
    fit_intercept=True,
    intercept_position="first"
):
    if not fit_intercept:
        return x
    ones = np.ones(
        len(x),
        dtype=x.dtype
    )
    return np.column_stack([ones, x] if intercept_position == "first" else [x, ones])


def _ridge_coefficients_values(
    x,
    y,
    *,
    alpha,
    fit_intercept=True,
    intercept_position="first",
    solver="augmented",
    scale_penalty_first=False
):
    """One ridge owner; explicit raw profiles preserve adapter accumulation order."""
    if solver == "augmented":
        center = x.mean(axis=0) if fit_intercept else None
        offset = float(y.mean()) if fit_intercept else 0.0
        design = x - center if fit_intercept else x
        target = y - offset if fit_intercept else y
        if alpha > 0.0:
            penalty = np.sqrt(float(alpha)) * np.eye(
                N=x.shape[1],
                dtype=x.dtype
            )
            design = np.vstack([design, penalty])
            target = np.concatenate(
                [target, np.zeros(
                    shape=x.shape[1],
                    dtype=y.dtype
                )]
            )
        slopes = np.linalg.lstsq(
            a=design,
            b=target,
            rcond=None
        )[0]
        if not fit_intercept:
            return slopes
        intercept = offset - center @ slopes
        return np.concatenate(
            [[intercept], slopes]
            if intercept_position == "first"
            else [slopes, [intercept]]
        )
    design = _linear_design_values(
        x=x,
        fit_intercept=fit_intercept,
        intercept_position=intercept_position
    )
    index = 0 if intercept_position == "first" else -1
    penalty = np.eye(
        N=design.shape[1],
        dtype=design.dtype
    )
    if solver not in {"normal", "normal_lstsq"}:
        raise ValueError("Unknown ridge solver profile.")
    if scale_penalty_first:
        penalty = float(alpha) * penalty
    if fit_intercept:
        penalty[index, index] = 0.0
    if not scale_penalty_first:
        penalty = float(alpha) * penalty
    gram = design.T @ design + penalty
    rhs = design.T @ y
    try:
        return np.linalg.solve(
            a=gram,
            b=rhs
        )
    except np.linalg.LinAlgError:
        if solver == "normal_lstsq":
            return np.linalg.lstsq(
                a=gram,
                b=rhs,
                rcond=None
            )[0]
        raise


def _linear_predict_values(
    x,
    coefficients,
    *,
    fit_intercept=True,
    intercept_position="first",
    method="separate"
):
    """Own linear projection; retain separate/augmented adapter arithmetic order."""
    if method == "augmented":
        return (
            _linear_design_values(
                x=x,
                fit_intercept=fit_intercept,
                intercept_position=intercept_position
            )
            @ coefficients
        )
    if method != "separate":
        raise ValueError("Unknown linear prediction profile.")
    if not fit_intercept:
        return x @ coefficients
    if intercept_position == "first":
        return coefficients[0] + x @ coefficients[1:]
    return coefficients[-1] + x @ coefficients[:-1]


def _feature_frame(frame):
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if frame.columns.has_duplicates:
        raise ValueError("Feature column labels must be unique.")
    return frame.to_numpy(
        dtype=np.float64,
        copy=True
    )


def fit_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    alpha: float = 1e-8,
    fit_intercept: bool = True,
    missing: Literal["raise", "drop"] = "raise"
) -> LinearFit:
    """Fit squared error + alpha*sum(coefficient**2), without penalizing intercept.

    Supply only training observations and targets available within that training
    boundary. This function never generates targets, selects folds or infers
    availability. X_train and y_train must have identical indices and order,
    including duplicates. Feature labels must be unique; no sorting/reindexing,
    imputation, standardization or clipping occurs.

    Compute in float64 via augmented least squares. alpha is finite/nonnegative;
    alpha=0 uses minimum-norm slopes for rank-deficient inputs. Intercept fits
    use training-only centering and reconstruct an unpenalized intercept. missing
    defaults to raise on any nonfinite input; drop explicitly selects complete
    pairs by position. At least one finite training row is required. Empty feature
    sets are supported (intercept-only or the explicit zero model). Return a new
    immutable LinearFit; never mutate caller data or an existing fit.
    """
    x = _feature_frame(frame=X_train)
    if not isinstance(y_train, pd.Series):
        raise TypeError("y_train must be a pandas Series.")
    if not X_train.index.equals(other=y_train.index):
        raise ValueError("X_train and y_train must have identical indices in the same order.")
    alpha = finite_non_negative(
        value=alpha,
        field="alpha"
    )
    _validate_boolean_parameter(value=fit_intercept, name="fit_intercept")
    if missing not in {"raise", "drop"}:
        raise ValueError("missing must be raise or drop.")
    y = y_train.to_numpy(
        dtype=np.float64,
        copy=True
    )
    finite = np.isfinite(x).all(axis=1) & np.isfinite(y)
    if missing == "raise" and not finite.all():
        raise ValueError("Training inputs contain nonfinite values; select missing='drop' explicitly to omit pairs.")
    if missing == "drop":
        x, y = x[finite], y[finite]
    if not len(y):
        raise ValueError("At least one finite training row is required.")
    coefficients = _ridge_coefficients_values(
        x=x,
        y=y,
        alpha=alpha,
        fit_intercept=fit_intercept
    )
    if not np.isfinite(coefficients).all():
        raise ValueError("Fit produced nonfinite coefficients.")
    intercept = float(coefficients[0]) if fit_intercept else 0.0
    slopes = coefficients[1:] if fit_intercept else coefficients
    return LinearFit(
        coefficients=tuple(float(v) for v in slopes),
        intercept=intercept,
        feature_names=tuple(X_train.columns),
        training_rows=len(y),
        alpha=alpha,
        fit_intercept=fit_intercept
    )


def predict_linear(
    X: pd.DataFrame,
    fitted: LinearFit
) -> pd.Series:
    """Project supplied features with a fixed LinearFit, retaining every row.

    Feature labels and order must match exactly; no implicit reindex or sorting.
    Return float64 Series named prediction, in the units of the fitted target.
    Any nonfinite feature makes that row NaN; nonfinite arithmetic results become
    NaN. Empty inputs preserve the index. No refit, target creation, horizon
    scaling, log/volatility transform or learned-state mutation occurs.
    """
    if not isinstance(fitted, LinearFit):
        raise TypeError("fitted must be a LinearFit.")
    x = _feature_frame(frame=X)
    if not X.columns.equals(
        other=pd.Index(
            data=fitted.feature_names,
            tupleize_cols=False
        )
    ):
        raise ValueError("Feature columns and order must match the fitted model.")
    if len(fitted.coefficients) != x.shape[1]:
        raise ValueError("Coefficient count must equal the number of features.")
    valid = np.isfinite(x).all(axis=1)
    output = np.full(
        shape=len(X),
        fill_value=np.nan,
        dtype=np.float64
    )
    coefficients = np.asarray(
        a=(
            ((fitted.intercept,) + tuple(fitted.coefficients))
            if fitted.fit_intercept
            else fitted.coefficients
        ),
        dtype=np.float64
    )
    if valid.any():
        output[valid] = _linear_predict_values(
            x=x[valid],
            coefficients=coefficients,
            fit_intercept=fitted.fit_intercept
        )
    result = pd.Series(
        data=output,
        index=X.index.copy(deep=True),
        name="prediction",
        dtype="float64"
    )
    return result.replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )


__all__ = ["LinearFit", "fit_ridge", "predict_linear"]
