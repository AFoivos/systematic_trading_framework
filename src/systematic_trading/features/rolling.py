"""Trailing statistics on supplied observations; shifts are nonnegative row counts."""

from __future__ import annotations
from . import _rolling as _kernels
import numpy as np
import pandas as pd
from ._validation import (
    positive_int,
    non_negative_int,
    probability,
    clean_numeric as _clean_numeric,
)


def _resolve_min_periods(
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


def compute_rolling_sum(
    series: pd.Series,
    *,
    window: int,
    min_periods: int | None = None,
    shift: int = 0
) -> pd.Series:
    """Sum supplied observations over a trailing window; return float32 on the full index.

    Coerce nonnumeric and infinite inputs to NaN. Default min_periods to window;
    shift the result by a nonnegative row count after computing the statistic.
    This is an arithmetic sum, without return compounding.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    resolved_min_periods = _resolve_min_periods(
        min_periods=min_periods,
        window=resolved_window
    )
    resolved_shift = non_negative_int(
        value=shift,
        field="shift"
    )
    source = (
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
    out = _kernels.rolling_values(
        series=source,
        statistic="sum",
        window=resolved_window,
        min_periods=resolved_min_periods
    )
    if resolved_shift:
        out = out.shift(periods=resolved_shift)
    out.name = f"{series.name}_rolling_sum_{resolved_window}"
    return out.astype(dtype="float32")


def compute_rolling_mean(
    series: pd.Series,
    *,
    window: int,
    min_periods: int | None = None,
    shift: int = 0
) -> pd.Series:
    """Average supplied observations over a trailing window, returning float32.

    Coerce nonnumeric and infinite inputs to NaN; min_periods defaults to window.
    Shift the completed statistic by a nonnegative row count. Retain input index
    and warm-up NaNs without filling or sorting observations.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    resolved_min_periods = _resolve_min_periods(
        min_periods=min_periods,
        window=resolved_window
    )
    resolved_shift = non_negative_int(
        value=shift,
        field="shift"
    )
    source = (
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
    out = _kernels.rolling_values(
        series=source,
        statistic="mean",
        window=resolved_window,
        min_periods=resolved_min_periods
    )
    if resolved_shift:
        out = out.shift(periods=resolved_shift)
    out.name = f"{series.name}_rolling_mean_{resolved_window}"
    return out.astype(dtype="float32")


def compute_rolling_std(
    series: pd.Series,
    *,
    window: int,
    min_periods: int | None = None,
    shift: int = 0,
    ddof: int = 0
) -> pd.Series:
    """Return trailing standard deviation as float32, with population ddof=0 by default.

    Coerce nonnumeric and infinite inputs to NaN; min_periods defaults to window.
    A nonnegative shift lags the completed result. No annualization is inferred.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    resolved_min_periods = _resolve_min_periods(
        min_periods=min_periods,
        window=resolved_window
    )
    resolved_shift = non_negative_int(
        value=shift,
        field="shift"
    )
    resolved_ddof = non_negative_int(
        value=ddof,
        field="ddof"
    )
    source = (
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
    out = _rolling_std_values(
        series=source,
        window=resolved_window,
        min_periods=resolved_min_periods,
        ddof=resolved_ddof
    )
    if resolved_shift:
        out = out.shift(periods=resolved_shift)
    out.name = f"{series.name}_rolling_std_{resolved_window}"
    return out.astype(dtype="float32")


def compute_rolling_zscore(
    series: pd.Series,
    *,
    window: int = 2520,
    shift: int = 1,
    ddof: int = 0
) -> pd.Series:
    """Standardize current values using trailing mean/std lagged one row by default.

    Use a complete window and population ddof=0; zero std yields NaN. Return
    float32 with the original name and index. Shift the statistics, not the current
    observation. Input conversion follows Series.astype(float), without imputation.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    if resolved_window <= 1:
        raise ValueError("window must be > 1.")
    resolved_shift = non_negative_int(
        value=shift,
        field="shift"
    )
    resolved_ddof = non_negative_int(
        value=ddof,
        field="ddof"
    )
    base = series.astype(dtype=float)
    out = _zscore_values(
        base=base,
        window=resolved_window,
        min_periods=resolved_window,
        shift=resolved_shift,
        ddof=resolved_ddof
    )
    out.name = series.name
    return out.astype(dtype="float32")


def compute_rolling_clip(
    series: pd.Series,
    *,
    window: int = 2520,
    lower_q: float = 0.01,
    upper_q: float = 0.99,
    shift: int = 1
) -> pd.Series:
    """Clip current values to trailing quantile bounds lagged one row by default.

    Require complete windows and lower_q < upper_q. Return unnamed float32 with
    NaN until both bounds are available. No full-sample quantiles are fitted.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    if resolved_window <= 1:
        raise ValueError("window must be > 1.")
    resolved_shift = non_negative_int(
        value=shift,
        field="shift"
    )
    q_low = probability(
        value=lower_q,
        field="lower_q"
    )
    q_high = probability(
        value=upper_q,
        field="upper_q"
    )
    if not q_low < q_high:
        raise ValueError("lower_q must be < upper_q.")
    lower = _kernels.rolling_values(
        series=series,
        statistic="quantile",
        window=resolved_window,
        min_periods=resolved_window,
        q=q_low
    ).shift(periods=resolved_shift)
    upper = _kernels.rolling_values(
        series=series,
        statistic="quantile",
        window=resolved_window,
        min_periods=resolved_window,
        q=q_high
    ).shift(periods=resolved_shift)
    valid_bounds = lower.notna() & upper.notna()
    out = pd.Series(
        data=np.nan,
        index=series.index,
        dtype="float32"
    )
    if bool(valid_bounds.any()):
        out.loc[valid_bounds] = np.minimum(
            np.maximum(
                series.loc[valid_bounds].astype(dtype=float),
                lower.loc[valid_bounds].astype(dtype=float)
            ),
            upper.loc[valid_bounds].astype(dtype=float)
        ).astype(dtype="float32")
    return out


def _rolling_linear_regression_values(values: np.ndarray) -> tuple[float, float, float]:
    return _kernels.ols_values(values=values)


def compute_rolling_linear_regression(
    series: pd.Series,
    *,
    window: int
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return trailing OLS slope, intercept and R² as three float32 Series.

    Fit against local row positions starting at zero, with a complete finite window.
    Nonnumeric and infinite inputs become NaN. Slope is input units per observation;
    a constant finite window has slope zero and R² one. Preserve the full index.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    if resolved_window < 2:
        raise ValueError("window must be >= 2.")
    source = (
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
    slope, intercept, r2 = _kernels.rolling_ols(
        series=source,
        window=resolved_window
    )
    slope.name = f"{series.name}_rolling_slope_{resolved_window}"
    intercept.name = f"{series.name}_rolling_intercept_{resolved_window}"
    r2.name = f"{series.name}_rolling_r2_{resolved_window}"
    return (slope.astype(dtype="float32"), intercept.astype(dtype="float32"), r2.astype(dtype="float32"))


def compute_rms(
    series: pd.Series,
    *,
    window: int = 48,
    shift: int = 0
) -> pd.Series:
    """Return trailing root mean square as float32 on the original index.

    Coerce nonnumeric and infinite inputs to NaN, require a complete window and
    optionally lag the result by shift observations. Output has the input units.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    resolved_shift = non_negative_int(
        value=shift,
        field="shift"
    )
    source = (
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
    out = _kernels.rms_values(
        series=source,
        window=resolved_window,
        min_periods=resolved_window
    )
    if resolved_shift:
        out = out.shift(periods=resolved_shift)
    out.name = f"{series.name}__root_mean_square"
    return out.astype(dtype="float32")


def _linear_slope(values: np.ndarray) -> float:
    return _kernels.ols_values(values=values)[0]


def compute_slope(
    series: pd.Series,
    *,
    window: int = 2,
    shift: int = 0
) -> pd.Series:
    """Fit a trailing linear slope against row positions and return float32.

    Coerce nonnumeric and infinite observations to NaN. Require a complete window,
    optionally lag the result, and retain index/warm-up NaNs. Units are input units
    per observation; a one-observation window has undefined slope and returns NaN.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    resolved_shift = non_negative_int(
        value=shift,
        field="shift"
    )
    source = (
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
    out = _kernels.rolling_ols(
        series=source,
        window=resolved_window
    )[0]
    if resolved_shift:
        out = out.shift(periods=resolved_shift)
    out.name = f"{series.name}__slope"
    return out.astype(dtype="float32")


def _zscore_values(
    base,
    *,
    window,
    min_periods,
    shift,
    ddof
):
    return _kernels.zscore_values(
        base=base,
        window=window,
        min_periods=min_periods,
        shift=shift,
        ddof=ddof
    )


def _resolve_mode(mode: str) -> str:
    aliases = {
        "abs_max": "absolute_maximum",
        "max": "maximum",
        "min": "minimum",
        "rms": "root_mean_square",
        "std": "standard_deviation",
        "sum": "sum_values",
        "var": "variance",
    }
    return aliases.get(
        str(mode).strip(),
        str(mode).strip()
    )


def compute_rolling_stat_transform(
    series: pd.Series,
    *,
    mode: str = "root_mean_square",
    window: int = 48,
    shift: int = 0
) -> pd.Series:
    """Compute a trailing numeric statistic after a nonnegative input shift; return float32. Modes cover extrema, mean, RMS, population std/variance and sum. Require a complete window and keep index/warm-up NaNs."""
    if isinstance(window, bool) or int(window) <= 1:
        raise ValueError("window must be > 1.")
    if isinstance(shift, bool) or int(shift) < 0:
        raise ValueError("shift must be >= 0.")
    source = _clean_numeric(series=series).shift(periods=int(shift))
    resolved_mode = _resolve_mode(mode=mode)
    statistics = {
        "maximum": "max",
        "minimum": "min",
        "mean": "mean",
        "standard_deviation": "std",
        "sum_values": "sum",
        "variance": "var",
    }
    if resolved_mode == "absolute_maximum":
        out = _kernels.rolling_values(
            series=source,
            window=int(window),
            min_periods=int(window),
            statistic="apply",
            function=lambda values: float(np.nanmax(a=np.abs(values))),
            raw=True
        )
    elif resolved_mode == "root_mean_square":
        out = _kernels.rms_values(
            series=source,
            window=int(window),
            min_periods=int(window),
            accumulation="numpy"
        )
    elif resolved_mode in statistics:
        out = _kernels.rolling_values(
            series=source,
            window=int(window),
            min_periods=int(window),
            statistic=statistics[resolved_mode],
            ddof=0
        )
    else:
        raise ValueError(f"Unsupported rolling_stat mode: {mode!r}.")
    out.name = f"{series.name}__{resolved_mode}"
    return out.astype(dtype="float32")


def _rolling_count_unchecked(
    series: pd.Series,
    *,
    window: int
) -> pd.Series:
    source = _clean_numeric(series=series)
    out = _kernels.rolling_values(
        series=source,
        statistic="count",
        window=int(window),
        min_periods=int(window)
    )
    out.name = f"{series.name}__length"
    return out.astype(dtype="float32")


def rolling_count(
    series: pd.Series,
    *,
    window: int = 48
) -> pd.Series:
    """Count nonmissing numeric observations in trailing row windows, as float32.

    Nonnumeric/infinite inputs become missing. Keep the initial window-1 rows
    missing, then report counts including zero for an entirely missing window.
    No row is dropped and no external feature library is required.
    """
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    window = positive_int(
        value=window,
        field="window"
    )
    return _rolling_count_unchecked(
        series=series,
        window=window
    )


rolling_stat = compute_rolling_stat_transform


def _rolling_std_values(
    series: pd.Series,
    *,
    window: int,
    min_periods: int,
    ddof: int
) -> pd.Series:
    return _kernels.rolling_values(
        series=series,
        statistic="std",
        window=window,
        min_periods=min_periods,
        ddof=ddof
    )


def _rolling_linear_slope(
    series: pd.Series,
    *,
    window: int
) -> pd.Series:
    return _kernels.rolling_ols(
        series=series,
        window=window
    )[0]
