"""One-period price returns with explicit missing-row handling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._validation import positive_int


def compute_returns(
    prices: pd.Series,
    log: bool = False,
    dropna: bool = False
) -> pd.Series:
    """Compute fractional simple returns or log price ratios without filling gaps.

    The previous observation is positional. Keep the complete input index by default;
    ``dropna=True`` removes every missing result. Log ratios that are nonpositive
    become NaN. Zero denominators retain NumPy's NaN/Inf behavior.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series.")
    returns = _lagged_return_values(
        prices=prices.astype(dtype=float),
        periods=1,
        log=log,
        mask_nonpositive=True
    )
    returns = pd.Series(
        data=returns,
        index=prices.index,
        name=prices.name
    )
    if dropna:
        returns = returns.dropna()
    returns.name = f"{prices.name}_{'logret' if log else 'ret'}"
    return returns


__all__ = ["compute_returns"]


def _lagged_price_ratio(
    prices: pd.Series,
    *,
    periods: int
) -> pd.Series:
    return _price_ratio_values(
        numerator=prices,
        denominator=prices.shift(periods=periods)
    )


def _price_ratio_values(
    numerator: pd.Series,
    denominator: pd.Series
) -> pd.Series:
    return numerator / denominator


def _log_price_ratio_values(
    numerator: pd.Series,
    denominator: pd.Series,
    *,
    mask_nonpositive=False
) -> pd.Series:
    """Own log-of-price-ratio arithmetic without changing caller input policies."""
    ratio = _price_ratio_values(
        numerator=numerator,
        denominator=denominator
    )

    return np.log(ratio.where(cond=ratio > 0) if mask_nonpositive else ratio)


def _lagged_return_values(
    prices: pd.Series,
    *,
    periods: int,
    log: bool,
    mask_nonpositive: bool
) -> pd.Series:
    if log:
        return _log_price_ratio_values(
            numerator=prices,
            denominator=prices.shift(periods=periods),
            mask_nonpositive=mask_nonpositive
        )

    return _lagged_price_ratio(
        prices=prices,
        periods=periods
    ) - 1.0


def lagged_return(
    prices: pd.Series,
    *,
    periods: int,
    log: bool = False
) -> pd.Series:
    """Return a trailing price change over periods observations without filling gaps.

    Keep float64, the full input index and unavailable initial observations as NaN.
    Log mode requires a positive price ratio; zero/negative ratios become NaN.
    Simple zero-denominator outcomes retain NumPy NaN/Inf behavior. periods is a
    positive Python int and counts observations, not elapsed clock time.
    """
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series.")

    periods = positive_int(
        value=periods,
        field="periods"
    )
    result = _lagged_return_values(
        prices=prices.astype(dtype=float),
        periods=periods,
        log=log,
        mask_nonpositive=True
    )

    return result.rename(index=f"{prices.name}_{'log_return' if log else 'return'}_{periods}")
