"""Future price-path labels on explicitly supplied observation grids."""

from __future__ import annotations
import numpy as np
import pandas as pd
from ._common import (
    _finite,
    _finite_number,
    _future_window as future_window,
    _positive_denominator,
    _positive_horizon,
    _numeric_series,
)


def _future_trend_slope(
    price,
    *,
    horizon,
    normalize_by_price
):
    matrix = future_window(
        values=price,
        horizon=horizon,
        prefix="price"
    )
    values = matrix.to_numpy(dtype=float)
    valid = np.isfinite(values).all(axis=1)
    slopes = np.full(
        shape=len(price),
        fill_value=np.nan,
        dtype=float
    )
    x = np.arange(
        1,
        horizon + 1,
        dtype=float
    )
    x_centered = x - float(x.mean())
    denom = float(np.square(x_centered).sum())
    if bool(valid.any()):
        y = values[valid]
        y_centered = y - y.mean(
            axis=1,
            keepdims=True
        )
        slopes[valid] = (y_centered * x_centered).sum(axis=1) / denom
    target = pd.Series(
        data=slopes,
        index=price.index,
        dtype=float
    )
    if normalize_by_price:
        target = target / price.abs().where(cond=price.abs() > 0.0)
    return target


def _future_path_efficiency(
    price,
    *,
    horizon,
    signed,
    path_floor
):
    path = pd.concat(
        objs=[price.shift(periods=-step).rename(index=f"path_{step}") for step in range(
            0,
            horizon + 1
        )],
        axis=1
    )
    valid = path.notna().all(axis=1)
    start = path.iloc[:, 0]
    terminal = path.iloc[:, -1]
    net_move = (terminal - start).abs()
    total_path = path.diff(axis=1).abs().iloc[:, 1:].sum(axis=1).where(cond=valid)
    denom = _positive_denominator(
        values=total_path,
        floor=path_floor,
        field="target.path_floor"
    )
    target = net_move / denom
    if signed:
        target = np.sign(terminal - start) * target
    target = _finite(
        values=pd.Series(
            data=target,
            index=price.index,
            dtype=float
        )
    )
    return target


def future_trend_slope(
    prices: pd.Series,
    *,
    horizon: int,
    normalize_by_price: bool = True
) -> pd.Series:
    """Fit slope on future prices t+1..t+horizon, requiring at least two observations.

    Slope units are price per observation, divided by abs(price[t]) by default.
    Require a complete finite future window, preserve the index and mask
    nonfinite results. This is a future label, never a trailing feature.
    """
    prices = _numeric_series(
        values=prices,
        name="prices"
    )
    horizon = _positive_horizon(horizon=horizon)
    if horizon < 2:
        raise ValueError("horizon must be >= 2.")
    return _finite(
        values=_future_trend_slope(
            price=prices,
            horizon=horizon,
            normalize_by_price=normalize_by_price
        )
    ).rename(index=None)


def future_path_efficiency(
    prices: pd.Series,
    *,
    horizon: int,
    signed: bool = True,
    path_floor: float = 1e-12
) -> pd.Series:
    """Divide endpoint movement by total absolute movement over t..t+horizon.

    Signed mode keeps the endpoint direction; unsigned mode uses its magnitude.
    Require a complete path and at least two future observations. Flat paths or
    total movement <= path_floor yield NaN. No gaps are filled or rows dropped.
    """
    prices = _numeric_series(
        values=prices,
        name="prices"
    )
    horizon = _positive_horizon(horizon=horizon)
    if horizon < 2:
        raise ValueError("horizon must be >= 2.")
    floor = _finite_number(
        value=path_floor,
        name="path_floor"
    )
    if floor <= 0:
        raise ValueError("path_floor must be > 0.")
    return _future_path_efficiency(
        price=prices,
        horizon=horizon,
        signed=signed,
        path_floor=floor
    ).rename(index=None)
