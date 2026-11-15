"""Money flow and volume-weighted transforms on supplied observations."""

from __future__ import annotations

from . import _rolling as _kernels
import numpy as np
import pandas as pd


def compute_mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 14
) -> pd.Series:
    """Return trailing Money Flow Index from aligned high, low, close and volume.

    Typical price is (high + low + close) / 3. Classify its changes into positive
    and negative money flow and sum over a complete ``window``. One-sided flow
    maps to 100 or 0; windows with no directional flow remain missing.
    """
    typical_price = (high + low + close) / 3.0
    raw_flow = typical_price * volume
    pos_flow = raw_flow.where(
        cond=typical_price.diff() > 0,
        other=0.0
    )
    neg_flow = raw_flow.where(
        cond=typical_price.diff() < 0,
        other=0.0
    )
    pos_sum = _kernels.rolling_values(
        series=pos_flow,
        statistic="sum",
        window=window,
        min_periods=window
    )
    neg_sum = _kernels.rolling_values(
        series=neg_flow,
        statistic="sum",
        window=window,
        min_periods=window
    )
    mfr = pos_sum / neg_sum.replace(
        to_replace=0,
        value=np.nan
    )
    mfi = 100 - 100 / (1 + mfr)
    mfi = mfi.where(
        cond=~((neg_sum == 0.0) & (pos_sum > 0.0)),
        other=100.0
    )
    mfi = mfi.where(
        cond=~((pos_sum == 0.0) & (neg_sum > 0.0)),
        other=0.0
    )
    mfi.name = f"mfi_{window}"
    return mfi


def compute_volume_zscore(
    volume: pd.Series,
    window: int = 20
) -> pd.Series:
    """Standardize current volume within a complete trailing window, including itself.

    Use population standard deviation (ddof=0). Constant-volume windows remain NaN;
    retain the input index and the initial incomplete-window observations.
    """
    z = _kernels.zscore_values(
        base=volume,
        window=window,
        min_periods=window,
        shift=0,
        ddof=0
    )
    z.name = f"volume_z_{window}"
    return z


def compute_volume_over_atr(
    volume: pd.Series,
    atr: pd.Series,
    *,
    window: int
) -> pd.Series:
    """Divide supplied volume by supplied ATR using pandas index alignment.

    No rolling calculation is performed. ``window`` only identifies the ATR length
    in the result name. Zero ATR retains pandas' NaN/Inf behavior.
    """
    out = volume.astype(dtype=float) / atr.astype(dtype=float)
    out.name = f"volume_over_atr_{window}"
    return out


def compute_vwap(
    price: pd.Series,
    volume: pd.Series,
    window: int = 20
) -> pd.Series:
    """Return rolling sum(price * volume) / sum(volume) for supplied observations.

    Require complete trailing windows for both sums. Zero total volume becomes
    NaN. The caller supplies the intended price Series and volume convention;
    no typical-price calculation, session reset or resampling is inferred.
    """
    if not isinstance(price, pd.Series) or not isinstance(volume, pd.Series):
        raise TypeError("price and volume must be pandas Series")
    if isinstance(window, bool) or int(window) <= 0:
        raise ValueError("VWAP window must be a positive integer.")
    resolved_window = int(window)
    price_float = price.astype(dtype=float)
    volume_float = volume.astype(dtype=float)
    dollar_volume = price_float * volume_float
    numerator = _kernels.rolling_values(
        series=dollar_volume,
        statistic="sum",
        window=resolved_window,
        min_periods=resolved_window
    )
    denominator = _kernels.rolling_values(
        series=volume_float,
        statistic="sum",
        window=resolved_window,
        min_periods=resolved_window
    )
    vwap = numerator / denominator.replace(
        to_replace=0.0,
        value=np.nan
    )
    vwap.name = f"vwap_{resolved_window}"
    return vwap


__all__ = [
    "compute_mfi",
    "compute_volume_zscore",
    "compute_volume_over_atr",
    "compute_vwap",
]
