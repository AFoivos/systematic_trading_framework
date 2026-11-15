"""Range, OHLC and supplied-return volatility calculations with explicit units."""

from __future__ import annotations

from .moving_averages import _ewm_values
from .returns import _log_price_ratio_values
from .variation import _squared_return_values

from . import _rolling as _kernels
from typing import Optional
import numpy as np
import pandas as pd
from .moving_averages import wilder_smooth
from numbers import Integral, Real
from ._validation import _aligned, clean_numeric
from .rolling import _rolling_linear_slope, _rolling_std_values


def compute_true_range(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series
) -> pd.Series:
    """
    Return the row-wise maximum of high-low, absolute high-minus-previous-close, and
    absolute low-minus-previous-close.

    Parameters
    ----------
    high : pd.Series
        High-price observations, or the upper endpoint when normalizing a scalar range.
    low : pd.Series
        Low-price observations, or the lower endpoint when normalizing a scalar range.
    close : pd.Series
        Closing-price Series aligned to the other bar inputs.
    """
    prev_close = close.shift(periods=1)
    ranges = pd.concat(
        objs=[high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1
    )
    tr = ranges.max(axis=1)
    tr.name = "true_range"
    return tr


def compute_atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
    method: str = "wilder"
) -> pd.Series:
    """
    Smooth true range using the requested ATR method and window, preserving the input
    bar index.

    Parameters
    ----------
    high : pd.Series
        High-price observations, or the upper endpoint when normalizing a scalar range.
    low : pd.Series
        Low-price observations, or the lower endpoint when normalizing a scalar range.
    close : pd.Series
        Closing-price Series aligned to the other bar inputs.
    window : int
        Trailing calculation length, expressed in observations. Default: ``14``.
    method : str
        ATR smoothing variant: wilder, wilder_ewm, or simple. Default: ``wilder``.
    """
    tr = compute_true_range(
        high=high,
        low=low,
        close=close
    )
    if method == "wilder":
        atr = wilder_smooth(
            series=tr,
            window=window
        )
    elif method == "wilder_ewm":
        atr = _ewm_values(
            series=tr,
            alpha=1.0 / float(window),
            adjust=False,
            min_periods=window,
            statistic="mean"
        )
    elif method == "simple":
        atr = _kernels.rolling_values(
            series=tr,
            statistic="mean",
            window=window,
            min_periods=window
        )
    else:
        raise ValueError("method must be 'wilder', 'wilder_ewm', or 'simple'")
    atr.name = f"atr_{window}"
    return atr


def compute_rolling_vol(
    returns: pd.Series,
    window: int,
    ddof: int = 1,
    annualization_factor: Optional[float] = None
) -> pd.Series:
    """Trailing standard deviation of supplied one-period returns.

    Require a full ``window`` of observations. ``ddof=1`` selects sample standard
    deviation; multiply by sqrt(annualization_factor) only when explicitly supplied.
    Return a Series on the input index in the same units as the supplied returns.
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    rets = returns.astype(dtype=float)
    vol = _kernels.rolling_values(
        series=rets,
        statistic="std",
        window=window,
        ddof=ddof
    )
    if annualization_factor is not None:
        vol = vol * np.sqrt(annualization_factor)
    vol.name = f"{returns.name}_rollvol_{window}"
    return vol


def compute_ewma_vol(
    returns: pd.Series,
    span: int,
    annualization_factor: Optional[float] = None
) -> pd.Series:
    """Exponentially weighted standard deviation of supplied one-period returns.

    Use pandas' bias-corrected EWM standard deviation with ``adjust=False`` and the
    specified span. Optional annualization multiplies by sqrt(annualization_factor).
    The first observation is missing because the estimator needs two observations.
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    rets = returns.astype(dtype=float)
    vol = _ewm_values(
        series=rets,
        span=span,
        adjust=False,
        statistic="std"
    )
    if annualization_factor is not None:
        vol = vol * np.sqrt(annualization_factor)
    vol.name = f"{returns.name}_ewmvol_{span}"
    return vol


__all__ = [
    "compute_true_range",
    "compute_atr",
    "compute_rolling_vol",
    "compute_ewma_vol",
]


def _ohlc_log_values(
    numerator,
    denominator,
    *,
    valid=None
):
    if valid is None:
        return _log_price_ratio_values(
            numerator=numerator,
            denominator=denominator
        )
    result = pd.Series(
        data=np.nan,
        index=numerator.index,
        dtype="float64"
    )
    result.loc[valid] = _log_price_ratio_values(
        numerator=numerator.loc[valid],
        denominator=denominator.loc[valid]
    )
    return result


def _rogers_satchell_values(
    open_,
    high,
    low,
    close,
    *,
    valid=None,
    clip_negative=False,
    close_first=False
):
    high_open = _ohlc_log_values(
        numerator=high,
        denominator=open_,
        valid=valid
    )
    high_close = _ohlc_log_values(
        numerator=high,
        denominator=close,
        valid=valid
    )
    low_open = _ohlc_log_values(
        numerator=low,
        denominator=open_,
        valid=valid
    )
    low_close = _ohlc_log_values(
        numerator=low,
        denominator=close,
        valid=valid
    )
    result = (
        high_close * high_open + low_close * low_open
        if close_first
        else high_open * high_close + low_open * low_close
    )
    return result.clip(lower=0.0) if clip_negative else result


def _ohlc_variance_values(
    open_,
    high,
    low,
    close,
    *,
    close_log_returns=None,
    log_range=None,
    clip_negative_rs=False,
    positive_inputs=False
):
    previous = close.shift(periods=1)
    close_valid = (close > 0.0) & (previous > 0.0) if positive_inputs else None
    range_valid = (high > 0.0) & (low > 0.0) if positive_inputs else None
    rs_valid = (
        ((open_ > 0.0) & (high > 0.0) & (low > 0.0) & (close > 0.0))
        if positive_inputs
        else None
    )
    if close_log_returns is None:
        close_log_returns = _ohlc_log_values(
            numerator=close,
            denominator=previous,
            valid=close_valid
        )
    elif close_valid is not None:
        close_log_returns = close_log_returns.where(cond=close_valid)
    if log_range is None:
        log_range = _ohlc_log_values(
            numerator=high,
            denominator=low,
            valid=range_valid
        )
    elif range_valid is not None:
        log_range = log_range.where(cond=range_valid)
    return pd.DataFrame(
        data={
            "close_to_close_variance": _squared_return_values(returns=close_log_returns),
            "parkinson_variance": _squared_return_values(returns=log_range)
            / (4.0 * np.log(2.0)),
            "rogers_satchell_variance": _rogers_satchell_values(
                open_=open_,
                high=high,
                low=low,
                close=close,
                valid=rs_valid,
                clip_negative=clip_negative_rs
            ),
            "log_range": log_range,
        },
        index=close.index
    )


def ohlc_variance_components(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    close_log_returns=None,
    log_range=None,
    clip_negative_rs=False
) -> pd.DataFrame:
    """Return float64 per-bar log-return variance measurements and log range.

    Columns are close_to_close_variance, parkinson_variance,
    rogers_satchell_variance and log_range. No smoothing/window/annualization or
    gap inference occurs. Each component requires only its own finite positive
    price endpoints; other missing OHLC fields do not invalidate an available
    component. Do not sort, repair high/low order or impose a data schema. Raw
    Rogers-Satchell can be negative on inconsistent bars; clipping is opt-in.

    Supplied close_log_returns/log_range must match index/order and are reused,
    not recalculated for verification. They must correspond to the supplied bar
    endpoints. First close-to-close measurement is unavailable without a previous
    close. Preserve duplicate/unsorted indices and every input row; nonnumeric
    inputs raise, nonfinite inputs or arithmetic results become NaN. Variances
    have squared log-return units, log_range has log-return units. Measurements
    at t require the supplied completed bar at t. Never mutate caller data.
    """
    from ._validation import _validate_boolean_parameter

    _aligned(
        open_,
        high,
        low,
        close,
        *(x for x in (close_log_returns, log_range) if x is not None)
    )
    _validate_boolean_parameter(clip_negative_rs, name="clip_negative_rs")
    source = [
        x.astype(dtype="float64").replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
        for x in (open_, high, low, close)
    ]
    supplied = [
        None if x is None else x.astype(dtype="float64").replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
        for x in (close_log_returns, log_range)
    ]
    result = _ohlc_variance_values(
        *source,
        close_log_returns=supplied[0],
        log_range=supplied[1],
        clip_negative_rs=clip_negative_rs,
        positive_inputs=True
    )
    result.index = close.index.copy(deep=True)
    return result.replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )


def _parkinson_volatility_validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 0:
        raise ValueError("window must be a positive integer.")


def _kernel_parkinson_volatility(
    *,
    _input_high_col,
    _input_low_col,
    window
):
    high = _input_high_col.astype(dtype=float)
    low = _input_low_col.astype(dtype=float)
    valid = (high > 0.0) & (low > 0.0)
    log_range = _ohlc_log_values(
        numerator=high,
        denominator=low,
        valid=valid
    )
    variance = _kernels.rolling_values(
        series=_squared_return_values(returns=log_range),
        statistic="mean",
        window=window,
        min_periods=window
    ) / (4.0 * np.log(2.0))
    return (np.sqrt(variance.clip(lower=0.0)),)


def parkinson_volatility(
    high: pd.Series,
    low: pd.Series,
    *,
    window: int = 20
) -> pd.Series:
    """Trailing Parkinson high/low volatility in per-observation log-return units. Require positive high/low, complete windows and clamp estimated variance below at zero; no annualization."""
    _aligned(high, low)
    _parkinson_volatility_validate_window(window=window)
    result = _kernel_parkinson_volatility(
        _input_high_col=high,
        _input_low_col=low,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=high.index,
        name="parkinson_volatility"
    )


def _garman_klass_volatility_validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 0:
        raise ValueError("window must be a positive integer.")


def _kernel_garman_klass_volatility(
    *,
    _input_open_col,
    _input_high_col,
    _input_low_col,
    _input_close_col,
    window
):
    open_ = _input_open_col.astype(dtype=float)
    high = _input_high_col.astype(dtype=float)
    low = _input_low_col.astype(dtype=float)
    close = _input_close_col.astype(dtype=float)
    valid = (open_ > 0.0) & (high > 0.0) & (low > 0.0) & (close > 0.0)
    log_hl = _ohlc_log_values(
        numerator=high,
        denominator=low,
        valid=valid
    )
    log_co = _ohlc_log_values(
        numerator=close,
        denominator=open_,
        valid=valid
    )
    per_bar_var = 0.5 * _squared_return_values(returns=log_hl) - (
        2.0 * np.log(2.0) - 1.0
    ) * _squared_return_values(returns=log_co)
    variance = _kernels.rolling_values(
        series=per_bar_var,
        statistic="mean",
        window=window,
        min_periods=window
    )
    return (np.sqrt(variance.clip(lower=0.0)),)


def garman_klass_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    window: int = 20
) -> pd.Series:
    """Trailing Garman-Klass OHLC volatility in per-observation log-return units. Require positive OHLC, complete windows and clamp negative estimated variance to zero; no annualization."""
    _aligned(
        open_,
        high,
        low,
        close
    )
    _garman_klass_volatility_validate_window(window=window)
    result = _kernel_garman_klass_volatility(
        _input_open_col=open_,
        _input_high_col=high,
        _input_low_col=low,
        _input_close_col=close,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=open_.index,
        name="garman_klass_volatility"
    )


def _yang_zhang_volatility_validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 1:
        raise ValueError("window must be an integer greater than 1.")


def _kernel_yang_zhang_volatility(
    *,
    _input_open_col,
    _input_high_col,
    _input_low_col,
    _input_close_col,
    window
):
    open_ = _input_open_col.astype(dtype=float)
    high = _input_high_col.astype(dtype=float)
    low = _input_low_col.astype(dtype=float)
    close = _input_close_col.astype(dtype=float)
    prev_close = close.shift(periods=1)
    valid_overnight = (open_ > 0.0) & (prev_close > 0.0)
    overnight = _ohlc_log_values(
        numerator=open_,
        denominator=prev_close,
        valid=valid_overnight
    )
    valid_oc = (open_ > 0.0) & (close > 0.0)
    open_close = _ohlc_log_values(
        numerator=close,
        denominator=open_,
        valid=valid_oc
    )
    valid_rs = (open_ > 0.0) & (high > 0.0) & (low > 0.0) & (close > 0.0)
    rogers_satchell = _rogers_satchell_values(
        open_=open_,
        high=high,
        low=low,
        close=close,
        valid=valid_rs,
        close_first=True
    )
    k = 0.34 / (1.34 + (window + 1.0) / (window - 1.0))
    overnight_var = _kernels.rolling_values(
        series=overnight,
        statistic="var",
        window=window,
        min_periods=window,
        ddof=1
    )
    open_close_var = _kernels.rolling_values(
        series=open_close,
        statistic="var",
        window=window,
        min_periods=window,
        ddof=1
    )
    rs_var = _kernels.rolling_values(
        series=rogers_satchell,
        statistic="mean",
        window=window,
        min_periods=window
    )
    variance = overnight_var + k * open_close_var + (1.0 - k) * rs_var
    return (np.sqrt(variance.clip(lower=0.0)),)


def yang_zhang_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    window: int = 20
) -> pd.Series:
    """Trailing Yang-Zhang OHLC volatility with sample overnight/open-close variance. Overnight means previous-close to current-open on the supplied grid, without calendar inference or annualization."""
    _aligned(
        open_,
        high,
        low,
        close
    )
    _yang_zhang_volatility_validate_window(window=window)
    result = _kernel_yang_zhang_volatility(
        _input_open_col=open_,
        _input_high_col=high,
        _input_low_col=low,
        _input_close_col=close,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=open_.index,
        name="yang_zhang_volatility"
    )


_volatility_of_volatility_clean_numeric = clean_numeric


def _volatility_of_volatility_validate_window(
    window: int,
    *,
    field: str
) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or int(window) < 2:
        raise ValueError(f"{field} must be an integer greater than or equal to 2.")


def _kernel_volatility_of_volatility(
    *,
    _input_volatility_col,
    window
):
    volatility = _volatility_of_volatility_clean_numeric(series=_input_volatility_col)
    vov = _rolling_std_values(
        series=volatility,
        window=window,
        min_periods=window,
        ddof=0
    )
    return (vov,)


def volatility_of_volatility(
    volatility: pd.Series,
    *,
    window: int = 96
) -> pd.Series:
    """Trailing population standard deviation of supplied volatility, in the same units. Clean nonnumeric/infinite values, require a complete window, and return float64."""
    _aligned(volatility)
    _volatility_of_volatility_validate_window(
        window=window,
        field="window"
    )
    result = _kernel_volatility_of_volatility(
        _input_volatility_col=volatility,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=volatility.index,
        name="volatility_of_volatility"
    )


def _trend_slope_values(
    price,
    volatility,
    *,
    window,
    annualize,
    annualization_periods
):
    slope = _rolling_linear_slope(
        series=price,
        window=window
    )
    if annualize:
        slope = slope * float(annualization_periods)
        volatility = volatility * np.sqrt(float(annualization_periods))
    fractional_slope = slope / price.abs().where(
        cond=price.abs() > 0.0,
        other=np.nan
    )
    ratio = fractional_slope / volatility.where(
        cond=volatility.abs() > 0.0,
        other=np.nan
    )
    return (slope, volatility, ratio)


def _trend_slope_volatility_validate_window(window: int) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or int(window) < 5:
        raise ValueError("window must be an integer greater than or equal to 5.")


def _trend_slope_volatility_validate_annualization(
    *,
    annualize: bool,
    periods_per_year: int | None
) -> int | None:
    if not annualize:
        return None
    if periods_per_year is None:
        raise ValueError("periods_per_year is required when annualize=True.")
    if (
        isinstance(periods_per_year, bool)
        or not isinstance(periods_per_year, Integral)
        or int(periods_per_year) <= 0
    ):
        raise ValueError("periods_per_year must be a positive integer when annualize=True.")
    return int(periods_per_year)


def trend_slope_volatility(
    prices: pd.Series,
    volatility: pd.Series,
    *,
    window: int = 96,
    annualize: bool = False,
    periods_per_year: int | None = None
) -> pd.DataFrame:
    """Return float64 slope, volatility and fractional-slope/volatility ratio columns.

    Supply decision-time return volatility, aligned with prices. Slope fits trailing
    prices against row positions. Annualization multiplies slope by periods/year
    and volatility by its square root; no sampling frequency or returns are inferred.
    """
    _aligned(prices, volatility)
    _trend_slope_volatility_validate_window(window=window)
    periods = _trend_slope_volatility_validate_annualization(
        annualize=annualize,
        periods_per_year=periods_per_year
    )
    slope, vol, ratio = _trend_slope_values(
        price=clean_numeric(series=prices),
        volatility=clean_numeric(series=volatility),
        window=window,
        annualize=annualize,
        annualization_periods=periods
    )
    return pd.DataFrame(
        data={"slope": slope, "volatility": vol, "ratio": ratio},
        index=prices.index
    )
