"""Trailing dependence, path, dispersion and geometric diagnostics on supplied Series."""

from __future__ import annotations

from . import _rolling as _kernels
from numbers import Integral, Real
import numpy as np
import pandas as pd
from ._validation import _aligned, positive_int, clean_numeric
from .rolling import _zscore_values
from .normalizations import _beta_parameters
from .efficiency import _path_efficiency_components
from ._validation import finite_non_negative, non_negative_int, positive_float


def _hurst_exponent_estimate_hurst(
    values: np.ndarray,
    lags: np.ndarray
) -> float:
    series = np.asarray(
        a=values,
        dtype=float
    )
    if not np.isfinite(series).all():
        return np.nan
    log_lags: list[float] = []
    log_tau: list[float] = []
    for lag in lags:
        diffs = series[lag:] - series[:-lag]
        tau = float(
            np.std(
                a=diffs,
                ddof=1
            )
        ) if diffs.size > 1 else np.nan
        if np.isfinite(tau) and tau > 0.0:
            log_lags.append(float(np.log(lag)))
            log_tau.append(float(np.log(tau)))
    if len(log_lags) < 3:
        return np.nan
    slope = float(
        np.polyfit(
            np.asarray(a=log_lags),
            np.asarray(a=log_tau),
            1
        )[0]
    )
    if not np.isfinite(slope):
        return np.nan
    return float(
        np.clip(
            a=slope,
            a_min=0.0,
            a_max=1.0
        )
    )


def _hurst_exponent_validate_window(
    window: int,
    *,
    name: str
) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _kernel_hurst_exponent(
    *,
    _input_price_col,
    min_lag,
    resolved_max_lag,
    window
):
    prices = _input_price_col.astype(dtype=float)
    lags = np.arange(
        int(min_lag),
        resolved_max_lag + 1,
        dtype=int
    )
    return (
        _kernels.rolling_values(
            series=prices,
            statistic="apply",
            window=window,
            min_periods=window,
            function=lambda values: _hurst_exponent_estimate_hurst(
                values=values,
                lags=lags
            ),
            raw=True
        ),
    )


def hurst_exponent(
    prices: pd.Series,
    *,
    window: int = 128,
    min_lag: int = 2,
    max_lag: int | None = None
) -> pd.Series:
    """Trailing log-lag/std-of-differences Hurst estimate, clipped to [0, 1]. Require at least three finite positive lag scales; preserve complete-window NaNs."""
    _aligned(prices)
    _hurst_exponent_validate_window(
        window=window,
        name="window"
    )
    _hurst_exponent_validate_window(
        window=min_lag,
        name="min_lag"
    )
    if max_lag is not None:
        _hurst_exponent_validate_window(
            window=max_lag,
            name="max_lag"
        )
        if max_lag >= window:
            raise ValueError("max_lag must be smaller than window.")
    if min_lag >= window:
        raise ValueError("min_lag must be smaller than window.")
    resolved_max_lag = (
        int(max_lag) if max_lag is not None else max(
            min(
                window // 2,
                20
            ),
            min_lag + 1
        )
    )
    if resolved_max_lag <= min_lag:
        raise ValueError("window must allow at least two lag values.")
    result = _kernel_hurst_exponent(
        _input_price_col=prices,
        min_lag=min_lag,
        resolved_max_lag=resolved_max_lag,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="hurst_exponent"
    )


def _fractal_dimension_katz_fractal_dimension(values: np.ndarray) -> float:
    series = np.asarray(
        a=values,
        dtype=float
    )
    if not np.isfinite(series).all():
        return np.nan
    if series.size < 2:
        return np.nan
    distances = np.sqrt(1.0 + np.diff(a=series) ** 2)
    path_length = float(np.sum(a=distances))
    if path_length == 0.0:
        return 1.0
    offsets = np.arange(
        series.size,
        dtype=float
    )
    radius = float(np.max(a=np.sqrt((offsets - offsets[0]) ** 2 + (series - series[0]) ** 2)))
    if radius == 0.0:
        return 1.0
    n = float(series.size)
    denominator = np.log10(n) + np.log10(radius / path_length)
    if denominator <= 0.0 or not np.isfinite(denominator):
        return np.nan
    return float(np.log10(n) / denominator)


def _fractal_dimension_validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 1:
        raise ValueError("window must be an integer greater than 1.")


def _kernel_fractal_dimension(
    *,
    _input_price_col,
    window
):
    prices = _input_price_col.astype(dtype=float)
    return (
        _kernels.rolling_values(
            series=prices,
            statistic="apply",
            window=window,
            min_periods=window,
            function=_fractal_dimension_katz_fractal_dimension,
            raw=True
        ),
    )


def katz_fractal_dimension(
    prices: pd.Series,
    *,
    window: int = 128
) -> pd.Series:
    """Trailing Katz dimension using this implementation's row/price geometry. It depends on the supplied price scale; no 2-H conversion or unit rescaling is inferred."""
    _aligned(prices)
    _fractal_dimension_validate_window(window=window)
    result = _kernel_fractal_dimension(
        _input_price_col=prices,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="katz_fractal_dimension"
    )


def _zscore_momentum_validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 1:
        raise ValueError("window must be an integer greater than 1.")


def _kernel_zscore_momentum(
    *,
    _input_price_col,
    window
):
    price = _input_price_col.astype(dtype=float)
    return (_zscore_values(
        base=price,
        window=window,
        min_periods=window,
        shift=0,
        ddof=0
    ),)


def zscore_momentum(
    prices: pd.Series,
    *,
    window: int = 20
) -> pd.Series:
    """Standardize current prices against their unshifted trailing mean/population std. Return float64 and preserve zero-variance and incomplete-window NaNs."""
    _aligned(prices)
    _zscore_momentum_validate_window(window=window)
    result = _kernel_zscore_momentum(
        _input_price_col=prices,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="zscore_momentum"
    )


def compute_rolling_autocorrelation(
    series: pd.Series,
    *,
    window: int,
    lag: int = 1,
    min_periods: int | None = None
) -> pd.Series:
    """Compute causal rolling correlation between a series and its lag."""
    if not isinstance(series, pd.Series):
        raise TypeError("series must be a pandas Series.")
    resolved_window = positive_int(
        value=window,
        field="window"
    )
    resolved_lag = positive_int(
        value=lag,
        field="lag"
    )
    resolved_min = (
        resolved_window
        if min_periods is None
        else positive_int(
            value=min_periods,
            field="min_periods"
        )
    )
    if resolved_min > resolved_window:
        raise ValueError("min_periods must be <= window.")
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
    out = _autocorrelation_values(
        source=source,
        window=resolved_window,
        lag=resolved_lag,
        min_periods=resolved_min
    )
    out.name = series.name
    return out.astype(dtype="float32")


rolling_autocorrelation = compute_rolling_autocorrelation


def _path_efficiency_values(
    values,
    steps,
    *,
    window,
    min_periods,
    eps,
    clip
):
    efficiency, _ = _path_efficiency_components(
        values=values,
        steps=steps,
        window=window,
        min_periods=min_periods,
        epsilon=eps,
        denominator_policy="mask",
        clip=clip
    )
    return efficiency.astype(dtype="float32")


def path_efficiency(
    prices: pd.Series,
    *,
    window: int,
    use_log_prices: bool = True,
    min_periods: int | None = None,
    eps: float = 1e-12,
    clip: bool = True
) -> pd.Series:
    """Return float32 trailing displacement/path length on raw or log prices.

    Require the endpoint lag even when min_periods allows partial path sums.
    Zero/small paths yield NaN. Log mode masks nonpositive prices. This positional
    measure uses a masked denominator; efficiency_ratio uses a floor and optional
    caller-supplied continuity. Both share full-precision path arithmetic.
    """
    _aligned(prices)
    window = positive_int(
        value=window,
        field="window"
    )
    minimum = (
        window
        if min_periods is None
        else positive_int(
            value=min_periods,
            field="min_periods"
        )
    )
    if minimum > window:
        raise ValueError("min_periods must be <= window.")
    if not isinstance(use_log_prices, bool) or not isinstance(clip, bool):
        raise ValueError("use_log_prices and clip must be boolean.")
    if (
        isinstance(eps, bool)
        or not isinstance(eps, Real)
        or (not np.isfinite(float(eps)))
        or (float(eps) < 0)
    ):
        raise ValueError("eps must be a finite number >= 0.")
    price = clean_numeric(series=prices)
    values = np.log(price.where(cond=price > 0.0)) if use_log_prices else price
    return _path_efficiency_values(
        values=values,
        steps=values.diff().abs(),
        window=window,
        min_periods=minimum,
        eps=eps,
        clip=clip
    ).rename(index="path_efficiency")


def _extrema_values(
    high_source,
    low_source,
    *,
    window,
    strict
):
    high = pd.to_numeric(
        arg=high_source,
        errors="coerce"
    ).astype(dtype=float)
    low = pd.to_numeric(
        arg=low_source,
        errors="coerce"
    ).astype(dtype=float)
    previous_max = _kernels.rolling_values(
        series=high.shift(periods=1),
        statistic="max",
        window=int(window),
        min_periods=int(window)
    )
    previous_min = _kernels.rolling_values(
        series=low.shift(periods=1),
        statistic="min",
        window=int(window),
        min_periods=int(window)
    )
    if strict:
        is_max = high.gt(other=previous_max)
        is_min = low.lt(other=previous_min)
    else:
        is_max = high.ge(other=previous_max)
        is_min = low.le(other=previous_min)
    is_max = is_max & high.notna() & previous_max.notna()
    is_min = is_min & low.notna() & previous_min.notna()
    values = pd.Series(
        data=0,
        index=high_source.index,
        dtype="int8"
    )
    values.loc[is_max & ~is_min] = 1
    values.loc[is_min & ~is_max] = -1
    return values


def rolling_extrema(
    high: pd.Series,
    low: pd.Series | None = None,
    *,
    window: int = 24,
    strict: bool = True
) -> pd.Series:
    """Flag current extrema against the previous full window, excluding current data.

    Return int8 +1 for a new high only, -1 for a new low only, and 0 for neither,
    both, or unavailable comparisons. Non-strict mode includes ties. Supplying one
    Series uses it for both high/low, without future confirmation or centered windows.
    """
    low = high if low is None else low
    _aligned(high, low)
    window = positive_int(
        value=window,
        field="window"
    )
    if not isinstance(strict, bool):
        raise TypeError("strict must be boolean.")
    return _extrema_values(
        high_source=high,
        low_source=low,
        window=window,
        strict=strict
    ).rename(index="rolling_extrema")


def _autocorrelation_values(
    source: pd.Series,
    *,
    window: int,
    lag: int,
    min_periods: int
) -> pd.Series:
    return _kernels.rolling_values(
        series=source,
        statistic="corr",
        window=window,
        min_periods=min_periods,
        other=source.shift(periods=lag)
    )


def _variance_ratio_values(
    one_period: pd.Series,
    horizon_returns: pd.Series,
    *,
    window: int,
    horizon: int,
    ddof: int,
    eps: float
) -> dict[str, pd.Series]:
    one_variance = _kernels.rolling_values(
        series=one_period,
        statistic="var",
        window=window,
        min_periods=window,
        ddof=ddof
    )
    horizon_variance = _kernels.rolling_values(
        series=horizon_returns,
        statistic="var",
        window=window,
        min_periods=window,
        ddof=ddof
    )
    denominator = (float(horizon) * one_variance).where(cond=one_variance.abs() > eps)
    return {
        "one_period_variance": one_variance,
        "horizon_variance": horizon_variance,
        "variance_ratio": horizon_variance / denominator,
    }


def variance_ratio_components(
    one_period_returns: pd.Series,
    horizon_returns: pd.Series,
    *,
    window: int,
    horizon: int,
    ddof: int = 1,
    eps: float = 0.0
) -> pd.DataFrame:
    """Return full-precision window variances and Var(horizon)/(horizon*Var(one)).

    Both inputs are supplied trailing returns on identical indices. The caller
    supplies their compounding/log convention and intended observation horizon.
    Require complete finite windows; ddof defaults to 1 and must be < window.
    abs(one-period variance)<=eps makes only the ratio unavailable. Units of the
    two return Series must match. No aggregation, filling, sorting or future
    endpoint is inferred; output columns are float64 on the full input index.
    """
    _aligned(one_period_returns, horizon_returns)
    window = positive_int(
        value=window,
        field="window"
    )
    if window < 2:
        raise ValueError("window must be >= 2.")
    horizon = positive_int(
        value=horizon,
        field="horizon"
    )
    ddof = non_negative_int(
        value=ddof,
        field="ddof"
    )
    if ddof >= window:
        raise ValueError("ddof must be smaller than window.")
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    one, aggregated = (
        value.astype(dtype=float).replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
        for value in (one_period_returns, horizon_returns)
    )
    return pd.DataFrame(
        data=_variance_ratio_values(
            one_period=one,
            horizon_returns=aggregated,
            window=window,
            horizon=horizon,
            ddof=ddof,
            eps=eps
        ),
        index=one.index
    )


def _half_life_values(
    beta: pd.Series,
    phi: pd.Series,
    *,
    method: str,
    eps: float,
    maximum: float | None
) -> pd.Series:
    if method == "ar1":
        available = phi.gt(other=0.0) & phi.lt(other=1.0) & beta.lt(other=-eps)
        result = -np.log(2.0) / np.log1p(beta.where(cond=available))
    else:
        result = (-np.log(2.0) / beta).where(cond=beta < -eps)
    return result if maximum is None else result.clip(
        lower=0.0,
        upper=maximum
    )


def _mean_reversion_values(
    values: pd.Series,
    *,
    window: int,
    eps: float,
    method: str,
    maximum: float | None,
    compute_intercept: bool = True
) -> dict[str, pd.Series | None]:
    beta, alpha = _beta_parameters(
        asset=values.diff(),
        benchmark=values.shift(periods=1),
        window=window,
        min_periods=window,
        shift_stats=False,
        eps=eps,
        compute_intercept=compute_intercept
    )
    phi = 1.0 + beta
    return {
        "alpha": alpha,
        "beta": beta,
        "phi": phi,
        "half_life": _half_life_values(
            beta=beta,
            phi=phi,
            method=method,
            eps=eps,
            maximum=maximum
        ),
    }


def rolling_mean_reversion(
    values: pd.Series,
    *,
    window: int,
    eps: float = 0.0,
    half_life_method: str = "ar1",
    max_half_life: float | None = None
) -> pd.DataFrame:
    """Fit delta(y[t])=alpha+beta*y[t-1] in complete trailing windows; return phi=1+beta.

    Reuse the full-precision covariance/beta owner with sample moments (ddof=1).
    The AR1 half-life is -log(2)/log1p(beta) only when 0<phi<1 and beta<-eps.
    Euler instead uses -log(2)/beta for beta<-eps; it is a continuous-time
    approximation and does not test discrete-time stability. Half-life counts
    observations. An explicit positive max_half_life caps it; None has no cap.
    Zero/small predictor variance or incomplete/nonfinite windows yield missing
    dependent results. No stationarity test, fitted global state, trade decision,
    resampling or future observation is implied. All columns are float64.
    """
    _aligned(values)
    window = positive_int(
        value=window,
        field="window"
    )
    if window < 2:
        raise ValueError("window must be >= 2.")
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    if not isinstance(half_life_method, str) or half_life_method not in (
        "ar1",
        "euler",
    ):
        raise ValueError("half_life_method must be 'ar1' or 'euler'.")
    maximum = (
        None
        if max_half_life is None
        else positive_float(
            value=max_half_life,
            field="max_half_life"
        )
    )
    source = values.astype(dtype=float).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    return pd.DataFrame(
        data=_mean_reversion_values(
            values=source,
            window=window,
            eps=eps,
            method=half_life_method,
            maximum=maximum
        ),
        index=values.index
    )


def _trend_correlation_values(
    values: pd.Series,
    positions: pd.Series,
    *,
    window: int
) -> pd.Series:
    return _kernels.rolling_values(
        series=values,
        statistic="corr",
        window=window,
        min_periods=window,
        other=positions
    )


def rolling_trend_correlation(
    values: pd.Series,
    *,
    window: int,
    positions: pd.Series | None = None
) -> pd.Series:
    """Correlate each complete finite trailing window with supplied numeric positions.

    Default positions are 0..len(values)-1 in row order, not elapsed clock time.
    Supply an aligned Series to select another explicit position/time scale.
    Return float64 on the complete input index. Constant windows, missing inputs
    and insufficient observations remain NaN. No OLS fit, sort or fill is used.
    """
    _aligned(values, *(() if positions is None else (positions,)))
    window = positive_int(
        value=window,
        field="window"
    )
    if window < 2:
        raise ValueError("window must be >= 2.")
    source = values.astype(dtype=float).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    position_values = (
        pd.Series(
            data=np.arange(
                len(values),
                dtype=float
            ),
            index=values.index
        )
        if positions is None
        else positions.astype(dtype=float).replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
    )
    return _trend_correlation_values(
        values=source,
        positions=position_values,
        window=window
    ).rename(index="trend_correlation")
