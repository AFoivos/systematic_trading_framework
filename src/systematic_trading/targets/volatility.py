"""Realized volatility over future observation windows for supervised labels."""

from __future__ import annotations

from numbers import Integral

import pandas as pd

from ._common import (
    _finite_number,
    _future_volatility,
    _future_window,
    _numeric_series,
    _positive_horizon,
)


def future_realized_volatility(
    returns: pd.Series,
    *,
    horizon: int,
    ddof: int = 0,
    annualization_factor: float | None = None
) -> pd.Series:
    """Return standard deviation of returns[t+1:t+horizon+1] as a label at t.

    Require a complete future window and retain the entire input index.
    ``ddof=0`` uses population standard deviation; ddof >= horizon yields NaN.
    Optional annualization multiplies by sqrt(annualization_factor), where the
    factor is the positive number of observations per year. Return an unnamed
    float Series in the supplied return units. No return convention, sampling
    frequency or missing observation is inferred or repaired.
    """
    returns = _numeric_series(
        values=returns,
        name="returns"
    )
    horizon = _positive_horizon(horizon=horizon)
    if isinstance(ddof, bool) or not isinstance(ddof, Integral) or ddof < 0:
        raise ValueError("ddof must be a nonnegative integer.")
    if annualization_factor is not None:
        annualization_factor = _finite_number(
            value=annualization_factor,
            name="annualization_factor"
        )
        if annualization_factor <= 0.0:
            raise ValueError("annualization_factor must be > 0.")
    return _future_volatility(
        steps=_future_window(
            values=returns,
            horizon=horizon
        ),
        ddof=int(ddof),
        annualization_factor=annualization_factor
    )


__all__ = ["future_realized_volatility"]
