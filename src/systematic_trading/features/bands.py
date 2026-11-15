"""Trailing price bands and their relative position statistics."""

from __future__ import annotations

from . import _rolling as _kernels
import pandas as pd


def add_bollinger_bands(
    close: pd.Series,
    window: int = 20,
    n_std: float = 2.0
) -> pd.DataFrame:
    """Return trailing mean, upper/lower bands, relative width and percent B.

    Use a complete ``window`` and population standard deviation (ddof=0). Bands are
    mean ± n_std * std; width is divided by the mean and percent B by band width.
    Zero denominators retain pandas' NaN/Inf behavior. Preserve the supplied index.
    """
    ma = _kernels.rolling_values(
        series=close,
        statistic="mean",
        window=window,
        min_periods=window
    )
    sd = _kernels.rolling_values(
        series=close,
        statistic="std",
        window=window,
        min_periods=window,
        ddof=0
    )
    upper = ma + n_std * sd
    lower = ma - n_std * sd
    band_width = (upper - lower) / ma
    percent_b = (close - lower) / (upper - lower)
    return pd.DataFrame(
        data={
            f"bb_ma_{window}": ma,
            f"bb_upper_{window}_{n_std}": upper,
            f"bb_lower_{window}_{n_std}": lower,
            f"bb_width_{window}_{n_std}": band_width,
            f"bb_percent_b_{window}_{n_std}": percent_b,
        }
    )


__all__ = ["add_bollinger_bands"]
