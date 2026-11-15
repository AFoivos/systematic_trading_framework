"""Stateless labels from supplied values and caller-calibrated thresholds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._common import _finite_number, _numeric_series


def _threshold_labels(
    values: pd.Series,
    *,
    threshold: float,
    valid_mask: pd.Series | None = None
) -> pd.Series:
    labels = pd.Series(
        data=np.nan,
        index=values.index,
        dtype="float32"
    )
    valid = values.notna() if valid_mask is None else valid_mask
    labels.loc[valid] = (values.loc[valid] > threshold).astype(dtype="float32")
    return labels


def _quantile_labels(
    values: pd.Series,
    *,
    low_value: float,
    high_value: float
) -> pd.Series:
    labels = pd.Series(
        data=np.nan,
        index=values.index,
        dtype="float32"
    )
    labels.loc[values <= float(low_value)] = 0.0
    labels.loc[values >= float(high_value)] = 1.0
    return labels


def threshold_labels(
    values: pd.Series,
    *,
    threshold: float = 0.0
) -> pd.Series:
    """Label nonmissing values as 1 strictly above threshold and 0 otherwise.

    Keep missing values, the complete input index and an unnamed float32 output.
    The threshold is finite and supplied explicitly; no parameter is fitted.
    """
    values = _numeric_series(
        values=values,
        name="values"
    )
    threshold = _finite_number(
        value=threshold,
        name="threshold"
    )
    return _threshold_labels(
        values=values,
        threshold=threshold
    )


def quantile_labels(
    values: pd.Series,
    *,
    low_value: float,
    high_value: float
) -> pd.Series:
    """Label values <= low_value as 0 and >= high_value as 1.

    Leave the middle region and missing observations as NaN in an unnamed
    float32 Series. Bounds are finite numeric cutoffs with low_value < high_value,
    not quantile probabilities. Fit them on training observations only and reuse
    the frozen values on validation/test data; this function never fits them.
    """
    values = _numeric_series(
        values=values,
        name="values"
    )
    low_value = _finite_number(
        value=low_value,
        name="low_value"
    )
    high_value = _finite_number(
        value=high_value,
        name="high_value"
    )
    if low_value >= high_value:
        raise ValueError("low_value must be less than high_value.")
    return _quantile_labels(
        values=values,
        low_value=low_value,
        high_value=high_value
    )


__all__ = ["threshold_labels", "quantile_labels"]
