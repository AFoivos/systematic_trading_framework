"""Trailing HAR design columns from caller-supplied numerical observations."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import _rolling
from ._validation import (
    _aligned,
    _validate_boolean_parameter,
    _validate_integral_parameter,
)


def _har_design_values(
    values,
    *,
    windows,
    include_current=True
):
    """Own each unique trailing mean once; callers supply cleaning and names."""
    columns = {"current": values} if include_current else {}
    for window in dict.fromkeys(int(value) for value in windows):
        columns[f"mean_{window}"] = _rolling.rolling_values(
            series=values,
            statistic="mean",
            window=window,
            min_periods=window
        )
    return pd.DataFrame(
        data=columns,
        index=values.index.copy(deep=True)
    )


def har_design(
    values: pd.Series,
    *,
    windows=(5, 15, 60, 240),
    include_current: bool = True
) -> pd.DataFrame:
    """Return float64 current/trailing-mean inputs without fitting or labeling.

    Columns are current (if selected) then mean_<window> in supplied window order.
    Windows are unique positive integers counting observations; each mean needs
    its complete window. With no windows, include_current=True gives current only.
    Nonfinite numerical values become NaN; nonnumeric values that cannot convert
    to float raise. Preserve every input row, index order and duplicate timestamp.
    No frequency, log/variance transform, gap reset, future target or market-data
    schema is inferred. Same units as values; no caller input is modified.
    """
    _aligned(values)
    _validate_boolean_parameter(value=include_current, name="include_current")
    if isinstance(windows, (str, bytes)):
        raise ValueError("windows must be a sequence of unique positive integers.")
    try:
        resolved = tuple(_validate_integral_parameter(value=w, name="window") for w in windows)
    except TypeError as exc:
        raise ValueError("windows must be a sequence of unique positive integers.") from exc
    if len(set(resolved)) != len(resolved):
        raise ValueError("windows must not contain duplicates.")
    if not resolved and not include_current:
        raise ValueError("Select at least one current or trailing-mean column.")
    source = values.astype(dtype=float).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    return _har_design_values(
        values=source,
        windows=resolved,
        include_current=include_current
    )


__all__ = ["har_design"]
