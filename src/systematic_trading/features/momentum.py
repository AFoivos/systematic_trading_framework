"""Trailing momentum and stochastic transforms on supplied observations."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd

from . import _rolling as _kernels
from .moving_averages import _ewm_values, compute_ema, wilder_smooth
from .normalizations import _range_fraction
from .returns import _lagged_return_values


def compute_rsi(
    prices: pd.Series,
    window: int = 14,
    method: str = "wilder"
) -> pd.Series:
    """
    Return RSI on [0, 100] from smoothed gains and losses. Use Wilder or simple
    smoothing, handling all-gain and all-loss windows explicitly.

    Parameters
    ----------
    window : int
        Trailing calculation length, expressed in observations. Default: ``14``.
    method : str
        RSI gain/loss smoothing variant: wilder or simple. Default: ``wilder``.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")
    delta = prices.diff(periods=1)
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    if method == "wilder":
        avg_gain = wilder_smooth(
            series=gains,
            window=window
        )
        avg_loss = wilder_smooth(
            series=losses,
            window=window
        )
    elif method == "simple":
        avg_gain = _kernels.rolling_values(
            series=gains,
            statistic="mean",
            window=window,
            min_periods=window
        )
        avg_loss = _kernels.rolling_values(
            series=losses,
            statistic="mean",
            window=window,
            min_periods=window
        )
    else:
        raise ValueError("method must be 'wilder' or 'simple'")
    rs = avg_gain / avg_loss.replace(
        to_replace=0.0,
        value=np.nan
    )
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.where(
        cond=~((avg_loss == 0.0) & (avg_gain > 0.0)),
        other=100.0
    )
    rsi = rsi.where(
        cond=~((avg_gain == 0.0) & (avg_loss > 0.0)),
        other=0.0
    )
    rsi = rsi.clip(
        lower=0.0,
        upper=100.0
    )
    rsi.name = f"{prices.name}_rsi_{window}"
    return rsi


def compute_price_momentum(
    prices: pd.Series,
    window: int
) -> pd.Series:
    """Return price / price.shift(window) - 1 as a fractional price change.

    The lag counts observations, with no filling or calendar resampling. Preserve
    the input index and leave positions without a lagged price missing.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")
    mom = _lagged_return_values(
        prices=prices,
        periods=window,
        log=False,
        mask_nonpositive=False
    )
    mom.name = f"{prices.name}_mom_{window}"
    return mom


def compute_return_momentum(
    returns: pd.Series,
    window: int
) -> pd.Series:
    """Sum supplied returns over a complete trailing window of observations.

    This is an arithmetic sum: log returns sum to a log-horizon return; simple
    returns are not compounded. Preserve the original index and warm-up NaNs.
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    mom = _kernels.rolling_values(
        series=returns,
        statistic="sum",
        window=window
    )
    mom.name = f"{returns.name}_mom_{window}"
    return mom


def compute_roc(
    close: pd.Series,
    window: int = 10
) -> pd.Series:
    """Return fractional rate of change over a positive integer observation lag.

    Compute close / close.shift(window) - 1 without filling gaps or multiplying by
    100. Keep the input index and missing values during the initial lag.
    """
    _validate_roc_window(window=window)
    roc = _lagged_return_values(
        prices=close,
        periods=window,
        log=False,
        mask_nonpositive=False
    )
    roc.name = f"roc_{window}"
    return roc


def _validate_roc_window(window: int | None) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or int(window) <= 0:
        raise ValueError("ROC window must be a positive integer.")


def compute_schaff_trend_cycle(
    close: pd.Series,
    *,
    fast: int = 23,
    slow: int = 50,
    cycle: int = 10,
    smooth: int = 3
) -> pd.Series:
    """Return Schaff Trend Cycle on [0, 100] from two stochastic/EMA stages.

    Apply fast-minus-slow EMA to supplied prices, normalize over trailing cycle
    windows and smooth each stage with ``adjust=False``. Complete normalization
    and smoothing windows determine availability; flat ranges remain missing.
    """
    if not isinstance(close, pd.Series):
        raise TypeError("close must be a pandas Series.")
    _validate_stc_params(
        fast=fast,
        slow=slow,
        cycle=cycle,
        smooth=smooth,
        long_cross_level=25.0,
        short_cross_level=75.0
    )
    ema_fast = compute_ema(
        prices=close.astype(dtype=float),
        span=fast
    )
    ema_slow = compute_ema(
        prices=close.astype(dtype=float),
        span=slow
    )
    oscillator = ema_fast - ema_slow
    first_stoch = _stochastic_normalize(
        series=oscillator,
        window=cycle
    )
    first_smooth = _ewm_values(
        series=first_stoch,
        span=smooth,
        adjust=False,
        min_periods=smooth,
        statistic="mean"
    )
    second_stoch = _stochastic_normalize(
        series=first_smooth,
        window=cycle
    )
    stc = _ewm_values(
        series=second_stoch,
        span=smooth,
        adjust=False,
        min_periods=smooth,
        statistic="mean"
    )
    stc = stc.clip(
        lower=0.0,
        upper=100.0
    )
    stc.name = "stc"
    return stc


def _stochastic_normalize(
    series: pd.Series,
    *,
    window: int
) -> pd.Series:
    low = _kernels.rolling_values(
        series=series,
        statistic="min",
        window=window,
        min_periods=window
    )
    high = _kernels.rolling_values(
        series=series,
        statistic="max",
        window=window,
        min_periods=window
    )
    normalized = _range_fraction(
        value=series,
        high=high,
        low=low,
        scale=100.0
    )
    return normalized.clip(
        lower=0.0,
        upper=100.0
    )


def _validate_stc_params(
    *,
    fast: int,
    slow: int,
    cycle: int,
    smooth: int,
    long_cross_level: float,
    short_cross_level: float
) -> None:
    for name, value in (
        ("fast", fast),
        ("slow", slow),
        ("cycle", cycle),
        ("smooth", smooth),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or int(value) <= 1
        ):
            raise ValueError(f"{name} must be an integer greater than 1.")
    if int(fast) >= int(slow):
        raise ValueError("fast must be less than slow.")
    for name, value in (
        ("long_cross_level", long_cross_level),
        ("short_cross_level", short_cross_level),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (not np.isfinite(float(value)))
        ):
            raise ValueError(f"{name} must be a finite number.")
        if not 0.0 <= float(value) <= 100.0:
            raise ValueError(f"{name} must be in [0, 100].")
    if float(long_cross_level) >= float(short_cross_level):
        raise ValueError("long_cross_level must be less than short_cross_level.")


def compute_stoch_k(
    close: pd.Series,
    high: pd.Series,
    low: pd.Series,
    window: int = 14
) -> pd.Series:
    """Return trailing stochastic %K on [0, 100] using aligned close/high/low.

    Normalize close within the lowest low and highest high of a complete trailing
    window. Zero-range windows remain NaN; clip out-of-range observations.
    """
    if not (
        isinstance(close, pd.Series)
        and isinstance(high, pd.Series)
        and isinstance(low, pd.Series)
    ):
        raise TypeError("close, high, low must be pandas Series")
    lowest_low = _kernels.rolling_values(
        series=low,
        statistic="min",
        window=window,
        min_periods=window
    )
    highest_high = _kernels.rolling_values(
        series=high,
        statistic="max",
        window=window,
        min_periods=window
    )
    k = _range_fraction(
        value=close,
        high=highest_high,
        low=lowest_low,
        scale=100.0
    )
    k = k.clip(
        lower=0.0,
        upper=100.0
    )
    k.name = f"{close.name}_stoch_k_{window}"
    return k


def compute_stoch_d(
    k: pd.Series,
    smooth: int = 3
) -> pd.Series:
    """Return the complete-window trailing mean of a supplied stochastic %K Series.

    ``smooth`` counts observations. Preserve the %K index and append the smoothing
    length to its name; no values are fitted or filled.
    """
    if not isinstance(k, pd.Series):
        raise TypeError("k must be a pandas Series")
    d = _kernels.rolling_values(
        series=k,
        statistic="mean",
        window=smooth,
        min_periods=smooth
    )
    d.name = f"{k.name}_d{smooth}"
    return d


def compute_stochastic_rsi(
    prices: pd.Series,
    rsi_period: int = 14,
    stoch_period: int = 14,
    k_period: int = 3,
    d_period: int = 3,
    oversold: float = 0.2,
    overbought: float = 0.8,
    prefix: str = "stoch_rsi",
    method: str = "wilder"
) -> pd.DataFrame:
    """Return smoothed stochastic RSI K and D columns on [0, 1].

    Compute RSI using the requested method, normalize within a full stoch_period
    window, then apply complete k_period and d_period means. Flat RSI ranges stay
    missing. Oversold/overbought bounds are validated; no trading signals are emitted.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series")
    for name, value in {
        "rsi_period": rsi_period,
        "stoch_period": stoch_period,
        "k_period": k_period,
        "d_period": d_period,
    }.items():
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("prefix must be a non-empty string")
    if not 0.0 <= float(oversold) <= 1.0:
        raise ValueError("oversold must be in [0, 1]")
    if not 0.0 <= float(overbought) <= 1.0:
        raise ValueError("overbought must be in [0, 1]")
    if float(oversold) >= float(overbought):
        raise ValueError("oversold must be less than overbought")
    rsi = compute_rsi(
        prices=prices.astype(dtype=float),
        window=rsi_period,
        method=method
    )
    lowest_rsi = _kernels.rolling_values(
        series=rsi,
        statistic="min",
        window=stoch_period,
        min_periods=stoch_period
    )
    highest_rsi = _kernels.rolling_values(
        series=rsi,
        statistic="max",
        window=stoch_period,
        min_periods=stoch_period
    )
    raw = _range_fraction(
        value=rsi,
        high=highest_rsi,
        low=lowest_rsi
    ).clip(
        lower=0.0,
        upper=1.0
    )
    k = _kernels.rolling_values(
        series=raw,
        statistic="mean",
        window=k_period,
        min_periods=k_period
    ).clip(
        lower=0.0,
        upper=1.0
    )
    d = _kernels.rolling_values(
        series=k,
        statistic="mean",
        window=d_period,
        min_periods=d_period
    ).clip(
        lower=0.0,
        upper=1.0
    )
    return pd.DataFrame(
        data={f"{prefix}_k": k, f"{prefix}_d": d},
        index=prices.index
    )


def compute_vol_normalized_momentum(
    returns: pd.Series,
    volatility: pd.Series,
    window: int,
    eps: float = 1e-08
) -> pd.Series:
    """Divide a complete-window return sum by supplied volatility plus eps.

    Returns and volatility must describe compatible units and observation timing.
    No volatility is estimated here. Series arithmetic follows pandas alignment;
    the return sum is not a compounded simple return.
    """
    if not isinstance(returns, pd.Series):
        raise TypeError("returns must be a pandas Series")
    if not isinstance(volatility, pd.Series):
        raise TypeError("volatility must be a pandas Series")
    raw_mom = compute_return_momentum(
        returns=returns,
        window=window
    )
    norm_mom = raw_mom / (volatility + eps)
    norm_mom.name = f"{returns.name}_norm_mom_{window}"
    return norm_mom


__all__ = [
    "compute_price_momentum",
    "compute_return_momentum",
    "compute_roc",
    "compute_rsi",
    "compute_schaff_trend_cycle",
    "compute_stoch_d",
    "compute_stoch_k",
    "compute_stochastic_rsi",
    "compute_vol_normalized_momentum",
]
