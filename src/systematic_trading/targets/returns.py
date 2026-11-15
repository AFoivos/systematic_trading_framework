"""Forward-horizon returns, aligned to the observation where the horizon starts."""

from __future__ import annotations

import pandas as pd

from ._common import (
    _aggregate_future_returns,
    _forward_price_return,
    _future_window,
    _numeric_series,
    _positive_horizon,
)


def forward_return(
    prices: pd.Series,
    *,
    horizon: int,
    log: bool = False
) -> pd.Series:
    """Return price[t+horizon] / price[t] - 1, or its log ratio.

    The horizon counts observations on the caller's sampling grid. Only the two
    endpoints are required; an interior gap is not filled and does not invalidate
    available endpoints. Missing endpoints and zero starting prices yield NaN.
    Log returns additionally require both prices to be positive. Preserve the
    full index, including the unavailable final horizon, and return an unnamed
    float Series. These future-derived values are labels, never causal features.
    """
    prices = _numeric_series(
        values=prices,
        name="prices"
    )
    horizon = _positive_horizon(horizon=horizon)
    result = _forward_price_return(
        prices=prices,
        horizon=horizon,
        log=log
    )
    return result.rename(index=None)


def forward_return_from_returns(
    returns: pd.Series,
    *,
    horizon: int,
    log: bool = False
) -> pd.Series:
    """Aggregate one-period returns from t+1 through t+horizon into a label.

    A supplied return at t describes the interval ending at t. Compound simple
    fractional returns as product(1+r)-1; sum logarithmic returns when log=True.
    Require every future observation in the window, without filling or dropping
    rows. Return an unnamed float Series on the complete input index, with the
    unavailable final horizon missing. Infinite inputs retain NumPy arithmetic.
    """
    returns = _numeric_series(
        values=returns,
        name="returns"
    )
    horizon = _positive_horizon(horizon=horizon)
    return _aggregate_future_returns(
        steps=_future_window(
            values=returns,
            horizon=horizon
        ),
        log=log
    )


__all__ = ["forward_return", "forward_return_from_returns"]
