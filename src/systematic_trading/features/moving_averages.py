"""Trailing moving averages and SMA-seeded Wilder smoothing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import _rolling as _kernels
from ._validation import _validate_boolean_parameter, _validate_integral_parameter


def compute_ema(
    prices: pd.Series,
    span: int,
    adjust: bool = False
) -> pd.Series:
    """
    Return the exponentially weighted mean of a price Series using pandas ewm. span
    controls decay and adjust selects normalized weights versus recursive calculation;
    preserve the index and name the output from the input Series.

    Parameters
    ----------
    span : int
        Exponential decay span in observations, passed to pandas ewm.
    adjust : bool
        Use normalized exponential weights when true, or the recursive EWM convention
        when false. Default: ``false``.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")
    ema = _ewm_values(
        series=prices,
        span=span,
        adjust=adjust
    )
    ema.name = f"{prices.name}_ema_{span}"
    return ema


def compute_sma(
    prices: pd.Series,
    *,
    window: int,
    min_periods: int | None = None
) -> pd.Series:
    """
    Return a trailing arithmetic mean of the supplied price Series. Default min_periods
    to window so incomplete windows remain missing.

    Parameters
    ----------
    window : int
        Trailing calculation length, expressed in observations.
    min_periods : int | None
        Minimum non-missing observations required for a rolling result. Default:
        ``null``.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")
    if min_periods is None:
        min_periods = window
    sma = _kernels.rolling_values(
        series=prices,
        statistic="mean",
        window=window,
        min_periods=min_periods
    )
    sma.name = f"{prices.name}_sma_{window}"
    return sma


def wilder_smooth(
    series: pd.Series,
    *,
    window: int
) -> pd.Series:
    """Classic Wilder smoothing with an initial ``window``-observation SMA seed."""
    if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
        raise ValueError("window must be a positive integer.")

    values = pd.to_numeric(
        arg=series,
        errors="coerce"
    ).to_numpy(dtype=float)

    output = np.full(
        shape=len(values),
        fill_value=np.nan,
        dtype=float
    )
    seed: list[float] = []
    state: float | None = None
    for pos, value in enumerate(iterable=values):
        if not np.isfinite(value):
            seed.clear()
            state = None
            continue
        if state is None:
            seed.append(float(value))
            if len(seed) < window:
                continue
            state = float(np.mean(a=seed[-window:]))
        else:
            state = (state * float(window - 1) + float(value)) / float(window)
        output[pos] = state
    return pd.Series(
        data=output,
        index=series.index,
        name=series.name,
        dtype=float
    )


def compute_twap(
    price: pd.Series,
    *,
    window: int = 20
) -> pd.Series:
    """Return the equally weighted trailing mean of supplied price observations.

    Require a complete ``window`` and retain its warm-up NaNs. Equal weights refer
    to observations; callers must supply an evenly spaced grid for a time average.
    """
    if not isinstance(price, pd.Series):
        raise TypeError("price must be a pandas Series")

    if isinstance(window, bool) or int(window) <= 0:
        raise ValueError("TWAP window must be a positive integer.")

    resolved_window = int(window)
    twap = _kernels.rolling_values(
        series=price.astype(dtype=float),
        statistic="mean",
        window=resolved_window,
        min_periods=resolved_window
    )

    twap.name = f"twap_{resolved_window}"
    return twap


def _ewm_values(
    series,
    *,
    span=None,
    alpha=None,
    adjust=False,
    min_periods=0,
    statistic="mean",
    ignore_na=False,
    bias=False,
    reset=None,
    preserve_missing=False
):
    """Own pandas EWM moments, preserving precision and explicit segment boundaries."""
    if reset is not None:
        result = series.astype(dtype="float64").copy(deep=True)
        result.iloc[:] = np.nan
        starts = np.unique(np.r_[0, np.flatnonzero(reset.to_numpy(dtype=bool))])
        for start, stop in zip(
            starts,
            np.r_[starts[1:], len(series)]
        ):
            if stop > start:
                result.iloc[start:stop] = _ewm_values(
                    series=series.iloc[start:stop],
                    span=span,
                    alpha=alpha,
                    adjust=adjust,
                    min_periods=min_periods,
                    statistic=statistic,
                    ignore_na=ignore_na,
                    bias=bias,
                    preserve_missing=preserve_missing
                ).to_numpy()
        return result

    weighted = series.ewm(
        span=span,
        alpha=alpha,
        adjust=adjust,
        min_periods=min_periods,
        ignore_na=ignore_na
    )

    if statistic not in {"mean", "std"}:
        raise ValueError("statistic must be mean or std.")

    result = weighted.std(bias=bias) if statistic == "std" else weighted.mean()
    return result.where(cond=series.notna()) if preserve_missing else result


def ewm_mean(
    values,
    *,
    span,
    adjust=False,
    min_periods=0,
    ignore_na=False,
    reset=None,
    preserve_missing=True
):
    """Return a float64 EWM mean of a supplied Series or DataFrame.

    Positive integral span counts observations; min_periods is a nonnegative
    observation count and may exceed span. adjust/ignore_na retain pandas weight
    conventions. By default unavailable inputs remain NaN in returned estimates,
    while internal EWM weights follow ignore_na. Explicit preserve_missing=False
    reports the carried estimate on unavailable observations; it never fills input.

    Optional identically indexed nonmissing boolean reset starts a new segment at
    each True row, with that row included in the new segment. No gap/calendar
    detection occurs. Keep every index row, order, label and column; duplicates and
    unsorted indices are supported. Nonnumeric inputs raise and nonfinite values
    become missing. No caller data changes, fitting, future reads or I/O.
    """
    if not isinstance(values, (pd.Series, pd.DataFrame)):
        raise TypeError("values must be a pandas Series or DataFrame.")
    span = _validate_integral_parameter(value=span, name="span")
    minimum = _validate_integral_parameter(
        value=min_periods,
        name="min_periods",
        minimum=0
    )
    for name, flag in [
        ("adjust", adjust),
        ("ignore_na", ignore_na),
        ("preserve_missing", preserve_missing),
    ]:
        _validate_boolean_parameter(value=flag, name=name)
    if reset is not None:
        if not isinstance(reset, pd.Series) or not values.index.equals(other=reset.index):
            raise ValueError("reset must be a Series with identical index and order.")
        if reset.isna().any() or not pd.api.types.is_bool_dtype(reset.dtype):
            raise ValueError("reset must contain nonmissing boolean values.")
    source = values.astype(dtype="float64").replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    if isinstance(source, pd.DataFrame) and source.shape[1] == 0:
        return source.copy(deep=True)
    result = _ewm_values(
        series=source,
        span=span,
        adjust=adjust,
        min_periods=minimum,
        ignore_na=ignore_na,
        reset=reset,
        preserve_missing=preserve_missing
    )
    result.index = values.index.copy(deep=True)
    return result


__all__ = ["compute_ema", "compute_sma", "compute_twap", "ewm_mean", "wilder_smooth"]
