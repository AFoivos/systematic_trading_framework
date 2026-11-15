"""Causal normalizations with explicit trailing statistics and denominator policies."""

from __future__ import annotations

from . import _rolling as _kernels
import numpy as np
import pandas as pd
from ._validation import (
    _aligned,
    clean_numeric,
    finite_non_negative,
    optional_min_periods,
    positive_float,
    positive_int,
)


def _window(
    window: int,
    min_periods: int | None
) -> tuple[int, int]:
    window = positive_int(
        value=window,
        field="window"
    )
    if window <= 1:
        raise ValueError("window must be > 1.")
    return (window, optional_min_periods(
        min_periods=min_periods,
        window=window
    ))


def _distance(
    base: pd.Series,
    ref: pd.Series,
    denominator: pd.Series
) -> pd.Series:
    return (base - ref) / denominator


def _fraction(
    numerator: pd.Series,
    denominator: pd.Series
) -> pd.Series:
    return numerator / denominator


def _range_position(
    value,
    high,
    low,
    *,
    window,
    clip
):
    high = _kernels.rolling_values(
        series=clean_numeric(series=high),
        statistic="max",
        window=window,
        min_periods=window
    )
    low = _kernels.rolling_values(
        series=clean_numeric(series=low),
        statistic="min",
        window=window,
        min_periods=window
    )
    position = _range_fraction(
        value=clean_numeric(series=value),
        high=high,
        low=low
    )
    return position.clip(
        lower=0.0,
        upper=1.0
    ) if clip else position


def _percent_rank(
    source,
    *,
    window,
    min_periods,
    shift_window
):
    if shift_window:
        values = source.to_numpy(dtype=float)
        ranks = np.full(
            shape=values.shape[0],
            fill_value=np.nan,
            dtype=float
        )
        for idx in range(values.shape[0]):
            history = values[max(
                0,
                idx - window
            ) : idx]
            history = history[np.isfinite(history)]
            current = values[idx]
            if history.size >= min_periods and np.isfinite(current):
                ranks[idx] = float((history <= current).sum() / history.size)
        return pd.Series(
            data=ranks,
            index=source.index
        )
    return _kernels.rolling_values(
        series=source,
        statistic="apply",
        window=window,
        min_periods=min_periods,
        function=lambda values: pd.Series(data=values).rank(pct=True).iloc[-1],
        raw=False
    )


def _median_abs_deviation(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    median = float(np.median(a=values))
    return float(np.median(a=np.abs(values - median)))


def _robust_zscore(
    source,
    *,
    window,
    min_periods,
    shift_stats,
    mad_scale
):
    median = _kernels.rolling_values(
        series=source,
        statistic="median",
        window=window,
        min_periods=min_periods
    )
    mad = _kernels.rolling_values(
        series=source,
        statistic="apply",
        window=window,
        min_periods=min_periods,
        function=_median_abs_deviation,
        raw=True
    )
    if shift_stats:
        median, mad = (median.shift(periods=1), mad.shift(periods=1))
    return _kernels.standardize(
        values=source,
        center=median,
        scale=(mad * mad_scale).replace(
            to_replace=0.0,
            value=np.nan
        )
    ).astype(dtype="float32")


def _beta_parameters(
    asset,
    benchmark,
    *,
    window,
    min_periods,
    shift_stats,
    eps=None,
    compute_intercept=True
):
    if compute_intercept:
        benchmark_mean = _kernels.rolling_values(
            series=benchmark,
            statistic="mean",
            window=window,
            min_periods=min_periods
        )
        asset_mean = _kernels.rolling_values(
            series=asset,
            statistic="mean",
            window=window,
            min_periods=min_periods
        )
    covariance = _kernels.rolling_values(
        series=asset,
        statistic="cov",
        window=window,
        min_periods=min_periods,
        other=benchmark
    )
    variance = _kernels.rolling_values(
        series=benchmark,
        statistic="var",
        window=window,
        min_periods=min_periods,
        ddof=1
    )
    denominator = (
        variance if eps is None else variance.where(
            cond=variance.abs() > eps,
            other=np.nan
        )
    )
    beta = covariance / denominator
    alpha = asset_mean - beta * benchmark_mean if compute_intercept else None
    if shift_stats:
        beta = beta.shift(periods=1)
        if alpha is not None:
            alpha = alpha.shift(periods=1)
    return (beta, alpha)


def _relative_volume(
    volume,
    *,
    window,
    min_periods,
    shift_stats,
    eps
):
    mean = _kernels.rolling_values(
        series=volume,
        statistic="mean",
        window=window,
        min_periods=min_periods
    )
    std = _kernels.rolling_values(
        series=volume,
        statistic="std",
        window=window,
        min_periods=min_periods,
        ddof=0
    )
    if shift_stats:
        mean, std = (mean.shift(periods=1), std.shift(periods=1))
    ratio = (volume / mean.where(
        cond=mean.abs() > eps,
        other=np.nan
    )).astype(dtype="float32")
    zscore = _kernels.standardize(
        values=volume,
        center=mean,
        scale=std.where(
            cond=std.abs() > eps,
            other=np.nan
        )
    ).astype(dtype="float32")
    return (ratio, zscore)


def atr_scaled_distance(
    base: pd.Series,
    reference: pd.Series,
    atr: pd.Series,
    *,
    eps: float = 1e-12
) -> pd.Series:
    """Return (base-reference)/ATR as float32; mask |ATR| <= eps and nonfinite inputs."""
    _aligned(
        base,
        reference,
        atr
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    atr = clean_numeric(series=atr)
    return (
        _distance(
            base=clean_numeric(series=base),
            ref=clean_numeric(series=reference),
            denominator=atr.where(
                cond=atr.abs() > eps,
                other=np.nan
            )
        )
        .astype(dtype="float32")
        .rename(index=None)
    )


def atr_fraction(
    atr: pd.Series,
    prices: pd.Series
) -> pd.Series:
    """Return ATR / price in fractional units; zero prices become NaN, without filling."""
    _aligned(atr, prices)
    return _fraction(
        numerator=atr.astype(dtype=float),
        denominator=prices.replace(
            to_replace=0,
            value=np.nan
        ).astype(dtype=float)
    ).rename(index=None)


def volatility_scaled_return(
    returns: pd.Series,
    volatility: pd.Series,
    *,
    eps: float = 1e-12
) -> pd.Series:
    """Return supplied returns / volatility as float32, masking |volatility| <= eps."""
    _aligned(returns, volatility)
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    vol = clean_numeric(series=volatility)
    return (
        _fraction(
            numerator=clean_numeric(series=returns),
            denominator=vol.where(
                cond=vol.abs() > eps,
                other=np.nan
            )
        )
        .astype(dtype="float32")
        .rename(index=None)
    )


def range_position(
    values: pd.Series,
    high: pd.Series,
    low: pd.Series,
    *,
    window: int = 20,
    clip: bool = True
) -> pd.Series:
    """Position current values within trailing high/low extrema; complete window, float32.

    Clip to [0, 1] by default. Flat ranges and invalid numeric observations stay
    missing; no observations are filled or dropped.
    """
    _aligned(
        values,
        high,
        low
    )
    window, _ = _window(
        window=window,
        min_periods=None
    )
    return (
        _range_position(
            value=values,
            high=high,
            low=low,
            window=window,
            clip=clip
        )
        .astype(dtype="float32")
        .rename(index=None)
    )


def rolling_percent_rank(
    series: pd.Series,
    *,
    window: int = 252,
    min_periods: int | None = None,
    shift_window: bool = True
) -> pd.Series:
    """Rank current values against a trailing window, returning float32 on [0, 1].

    By default exclude current observations and count prior values <= current.
    With shift_window=False use pandas average ranks including current values;
    ties therefore follow a different convention. Invalid numeric values become
    NaN. min_periods counts available observations, not elapsed time.
    """
    _aligned(series)
    window, minimum = _window(
        window=window,
        min_periods=min_periods
    )
    return (
        _percent_rank(
            source=clean_numeric(series=series),
            window=window,
            min_periods=minimum,
            shift_window=shift_window
        )
        .astype(dtype="float32")
        .rename(index=None)
    )


def robust_zscore(
    series: pd.Series,
    *,
    window: int = 252,
    min_periods: int | None = None,
    shift_stats: bool = True,
    mad_scale: float = 1.4826
) -> pd.Series:
    """Standardize against trailing median and scaled MAD, lagged one row by default.

    Return unnamed float32 on the complete input index. Zero MAD yields NaN.
    Shift the statistics, not the current observation; no global state is fitted.
    """
    _aligned(series)
    window, minimum = _window(
        window=window,
        min_periods=min_periods
    )
    scale = positive_float(
        value=mad_scale,
        field="mad_scale"
    )
    return _robust_zscore(
        source=clean_numeric(series=series),
        window=window,
        min_periods=minimum,
        shift_stats=shift_stats,
        mad_scale=scale
    ).rename(index=None)


def rolling_beta_residual(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    *,
    window: int = 252,
    min_periods: int | None = None,
    shift_stats: bool = True,
    eps: float = 1e-12
) -> pd.DataFrame:
    """Return float32 residual, beta and alpha columns from trailing OLS moments.

    Residual = asset - (alpha + beta*benchmark). Use sample covariance/variance;
    parameters exclude the current row by default. Mask small benchmark variance.
    These per-row trailing estimates do not fit a full-dataset regression model.
    """
    _aligned(asset_returns, benchmark_returns)
    window, minimum = _window(
        window=window,
        min_periods=min_periods
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    asset, benchmark = (clean_numeric(series=asset_returns), clean_numeric(series=benchmark_returns))
    beta, alpha = _beta_parameters(
        asset=asset,
        benchmark=benchmark,
        window=window,
        min_periods=minimum,
        shift_stats=shift_stats,
        eps=eps
    )
    return pd.DataFrame(data={"residual": asset - (alpha + beta * benchmark), "beta": beta, "alpha": alpha}).astype(dtype="float32")


def relative_volume(
    volume: pd.Series,
    *,
    window: int = 96,
    min_periods: int | None = None,
    shift_stats: bool = True,
    eps: float = 1e-12,
    include_zscore: bool = False
) -> pd.DataFrame:
    """Return float32 relative_volume and optional zscore columns on the full index.

    Divide current volume by trailing mean; optionally standardize with population
    std. Statistics exclude current volume by default. Mask small denominators.
    """
    _aligned(volume)
    window, minimum = _window(
        window=window,
        min_periods=min_periods
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    ratio, zscore = _relative_volume(
        volume=clean_numeric(series=volume),
        window=window,
        min_periods=minimum,
        shift_stats=shift_stats,
        eps=eps
    )
    result = pd.DataFrame(data={"relative_volume": ratio})
    if include_zscore:
        result["zscore"] = zscore
    return result


def _range_span(
    high: pd.Series,
    low: pd.Series
) -> pd.Series:
    return high - low


def _range_fraction(
    value: pd.Series,
    high: pd.Series,
    low: pd.Series,
    *,
    scale: float = 1.0,
    span: pd.Series | None = None,
    offset: pd.Series | None = None
) -> pd.Series:
    """Normalize without cleaning/casts; reuse supplied span or value-low offset."""
    denominator = _range_span(
        high=high,
        low=low
    ) if span is None else span
    distance = value - low if offset is None else offset
    return _fraction(
        numerator=scale * distance,
        denominator=denominator.replace(
            to_replace=0.0,
            value=np.nan
        )
    )


def _centered_location(
    values: pd.Series | None = None,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    *,
    span: pd.Series | None = None,
    location: pd.Series | None = None
) -> pd.Series:
    """Center a supplied location, or retain the direct (2*value-high-low)/span order."""
    if location is not None:
        return 2.0 * location - 1.0
    return _fraction(
        numerator=2.0 * values - high - low,
        denominator=span
    )
