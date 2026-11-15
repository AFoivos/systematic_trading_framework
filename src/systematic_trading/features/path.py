"""Strictly trailing maximum relative excursions from running path extrema."""

from __future__ import annotations

from functools import partial
import numpy as np
import pandas as pd
from ..evaluation.paths import _relative_path
from ._rolling import rolling_values
from ._validation import _aligned, positive_int


def _path_extreme_values(
    values: np.ndarray,
    *,
    direction: str
) -> float:
    if not np.isfinite(values).all() or len(values) < 2:
        return np.nan
    path = _relative_path(
        values=pd.Series(data=values),
        direction=direction
    ).to_numpy()
    return float(np.min(a=path) if direction == "down" else np.max(a=path))


_max_drawdown_values = partial(
    _path_extreme_values,
    direction="down"
)
_max_drawup_values = partial(
    _path_extreme_values,
    direction="up"
)


def _rolling_extreme(
    values: pd.Series,
    *,
    window: int,
    direction: str
) -> pd.Series:
    _aligned(values)
    window = positive_int(
        value=window,
        field="window"
    )
    if window < 2:
        raise ValueError("window must be >= 2.")
    return rolling_values(
        series=values.astype(dtype=float),
        window=window,
        min_periods=window,
        statistic="apply",
        function=partial(
            _path_extreme_values,
            direction=direction
        ),
        raw=True
    )


def rolling_max_drawdown(
    values: pd.Series,
    *,
    window: int = 48
) -> pd.Series:
    """Return worst value/running-peak - 1 within each full finite trailing window.

    Output is float64, in fractions on the complete index. Reference resets to the
    first value of each window, without an implicit initial-capital floor. Fewer
    than window observations or any nonfinite observation produce NaN. A zero
    reference keeps the window's original NumPy NaN/Inf reduction semantics.
    """
    return _rolling_extreme(
        values=values,
        window=window,
        direction="down"
    ).rename(index="rolling_max_drawdown")


def rolling_max_drawup(
    values: pd.Series,
    *,
    window: int = 48
) -> pd.Series:
    """Return largest value/running-trough - 1 within a complete finite window.

    Output is float64 in fractions with no initial-reference floor or clipping.
    Preserve missing windows and zero-reference NaN/Inf behavior; periods count
    supplied observations, not elapsed time, and no future observations are read.
    """
    return _rolling_extreme(
        values=values,
        window=window,
        direction="up"
    ).rename(index="rolling_max_drawup")
