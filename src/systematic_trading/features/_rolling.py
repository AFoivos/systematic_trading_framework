"""Pure, full-precision trailing kernels; callers own cleaning, names and casts."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np
import pandas as pd


def rolling_values(
    series: pd.Series,
    *,
    window: int,
    statistic: str,
    min_periods: int | None = None,
    ddof: int = 1,
    q: float = 0.5,
    other: pd.Series | None = None,
    function: Callable | None = None,
    raw: bool = False
) -> pd.Series:
    """Evaluate a pandas trailing statistic without modifying or cleaning inputs.

    Keep pandas accumulation precision and missing-window semantics. ddof applies
    only to std/variance; q to quantiles; other to covariance/correlation. This
    internal dispatcher has no dataset schema, alignment or market-data policy.
    Evaluate a trailing pandas statistic without modifying or cleaning inputs.

    Parameters
    ----------
    statistic : str
        Calculation to perform: "mean", "sum", "min", "max", "median",
        "count", "std", "var", "quantile", "cov", "corr", or "apply".
    other : pd.Series or None, default None
        Second series for "cov" or "corr". None uses series itself.
        Pandas handles index alignment. Ignored for other statistics.
    function : callable or None, default None
        Required for "apply": a function returning one numeric scalar
        per window. Ignored for other statistics.
    raw : bool, default False
        For "apply", pass each window to function as a pd.Series when
        False or a NumPy array when True. Ignored for other statistics.
    """
    rolling = series.rolling(
        window=window,
        min_periods=min_periods
    )
    if statistic in {"std", "var"}:
        return getattr(
            rolling,
            statistic
        )(ddof=ddof)
    if statistic == "quantile":
        return rolling.quantile(q=q)
    if statistic in {"cov", "corr"}:
        return getattr(
            rolling,
            statistic
        )(other)
    if statistic == "apply":
        return rolling.apply(
            func=function,
            raw=raw
        )
    if statistic not in {"mean", "sum", "min", "max", "median", "count"}:
        raise ValueError(f"Unsupported trailing statistic: {statistic!r}.")
    return getattr(
        rolling,
        statistic
    )()


def standardize(
    values: pd.Series,
    center: pd.Series,
    scale: pd.Series
) -> pd.Series:
    """Subtract supplied centers and divide by supplied, already-masked scales."""
    return (values - center) / scale


def zscore_values(
    base: pd.Series,
    *,
    window: int,
    min_periods: int,
    shift: int,
    ddof: int
) -> pd.Series:
    """Standardize each observation against trailing moments.

    Compute the rolling mean and standard deviation on the supplied series,
    then shift both by the supplied row offset. Zero standard deviations
    produce NaN scores.
    """
    mean = rolling_values(
        series=base,
        window=window,
        min_periods=min_periods,
        statistic="mean"
    )
    std = rolling_values(
        series=base,
        window=window,
        min_periods=min_periods,
        statistic="std",
        ddof=ddof
    )
    scale = std.shift(periods=shift).replace(
        to_replace=0.0,
        value=np.nan
    )
    return standardize(
        values=base,
        center=mean.shift(periods=shift),
        scale=scale
    )


def rms_values(
    series: pd.Series,
    *,
    window: int,
    min_periods: int,
    accumulation: str = "pandas"
) -> pd.Series:
    """Return RMS with explicit pandas-compensated or NumPy window accumulation.

    The two pre-existing interfaces retain their floating-point accumulation
    conventions; no float32 cast happens in this kernel.
    """
    if accumulation == "pandas":
        return rolling_values(
            series=series.pow(other=2),
            window=window,
            min_periods=min_periods,
            statistic="mean"
        ).pow(other=0.5)
    if accumulation == "numpy":
        return rolling_values(
            series=series,
            window=window,
            min_periods=min_periods,
            statistic="apply",
            raw=True,
            function=lambda values: float(np.sqrt(np.nanmean(a=np.square(values))))
        )
    raise ValueError("accumulation must be pandas or numpy.")


def _fit_ols(values: np.ndarray) -> tuple[float, float, float]:
    x = np.arange(
        values.size,
        dtype=float
    )
    x_mean = float(x.mean())
    y = values.astype(dtype=float)
    y_mean = float(y.mean())
    x_centered = x - x_mean
    y_centered = y - y_mean
    denom = float(
        np.dot(
            a=x_centered,
            b=x_centered
        )
    )
    if denom == 0.0:
        return float("nan"), float("nan"), float("nan")
    slope = float(
        np.dot(
            a=x_centered,
            b=y_centered
        ) / denom
    )
    intercept = y_mean - slope * x_mean
    fitted = intercept + slope * x
    ss_tot = float(
        np.dot(
            a=y_centered,
            b=y_centered
        )
    )
    eps = np.finfo(float).eps
    if ss_tot <= eps:
        r2 = 1.0 if float(
            np.dot(
                a=y - fitted,
                b=y - fitted
            )
        ) <= eps else float("nan")
    else:
        residuals = y - fitted
        r2 = float(
            np.clip(
                a=1.0 - float(
                    np.dot(
                        a=residuals,
                        b=residuals
                    )
                ) / ss_tot,
                a_min=0.0,
                a_max=1.0
            )
        )
    return slope, intercept, r2


def ols_values(values: np.ndarray) -> tuple[float, float, float]:
    """Return undefined coefficients for nonfinite windows; otherwise fit once."""
    if not bool(np.isfinite(values).all()):
        return float("nan"), float("nan"), float("nan")
    return _fit_ols(values=values)


def rolling_ols(
    series: pd.Series,
    *,
    window: int
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Fit each complete finite window once and return float64 slope/intercept/R².

    Local x positions start at zero. One-point windows have undefined coefficients.
    There is no global fit, persistent state or use of observations after the row.
    """
    values = series.to_numpy(dtype=float)
    output = np.full(
        shape=(len(values), 3),
        fill_value=np.nan,
        dtype=float
    )
    for end in range(
        window - 1,
        len(values)
    ):
        output[end] = ols_values(values=values[end - window + 1 : end + 1])
    return tuple(
        pd.Series(
            data=output[:, col],
            index=series.index,
            name=series.name
        )
        for col in range(3)
    )
