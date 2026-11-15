"""Future high/low excursions relative to the decision-time price, without fills."""

from __future__ import annotations
import pandas as pd
from ._common import (
    _choice,
    _finite,
    _finite_number,
    _future_window,
    _positive_denominator,
    _positive_horizon,
    _target_inputs,
)


def _future_extremes(
    high,
    low,
    *,
    horizon
):
    high_window = _future_window(
        values=high,
        horizon=horizon,
        prefix="high"
    )
    low_window = _future_window(
        values=low,
        horizon=horizon,
        prefix="low"
    )
    valid = high_window.notna().all(axis=1) & low_window.notna().all(axis=1)
    return high_window.max(axis=1).where(cond=valid).astype(dtype=float), low_window.min(axis=1).where(cond=valid).astype(dtype=float)


def _mfe_values(
    price,
    max_high,
    min_low,
    *,
    direction
):
    long_mfe = _finite(values=max_high / price - 1.0)
    short_mfe = _finite(values=1.0 - min_low / price)
    if direction == "long":
        return long_mfe
    if direction == "short":
        return short_mfe
    return long_mfe.where(
        cond=long_mfe.abs() >= short_mfe.abs(),
        other=-short_mfe
    )


def _mae_values(
    price,
    max_high,
    min_low,
    *,
    direction
):
    long_mae = _finite(values=min_low / price - 1.0)
    short_mae = _finite(values=1.0 - max_high / price)
    if direction == "long":
        return long_mae
    if direction == "short":
        return short_mae
    upside_adverse = _finite(values=max_high / price - 1.0)
    return long_mae.where(
        cond=long_mae.abs() >= upside_adverse.abs(),
        other=upside_adverse
    )


def future_mfe(
    prices: pd.Series,
    high: pd.Series,
    low: pd.Series,
    *,
    horizon: int,
    direction: str = "long"
) -> pd.Series:
    """Return fractional favorable excursion over bars t+1 through t+horizon.

    Require complete high and low windows. Short PnL uses 1-price/entry; signed
    selects the larger absolute long/short favorable excursion, with long winning
    ties. No zero clipping, barrier order, fills or costs are inferred.
    """
    prices, high, low = _target_inputs(
        prices,
        high,
        low
    )
    horizon = _positive_horizon(horizon=horizon)
    direction = _choice(
        value=direction,
        name="direction",
        choices={"long", "short", "signed"}
    )
    maximum, minimum = _future_extremes(
        high=high,
        low=low,
        horizon=horizon
    )
    return _mfe_values(
        price=prices,
        max_high=maximum,
        min_low=minimum,
        direction=direction
    ).rename(index=None)


def future_mae(
    prices: pd.Series,
    high: pd.Series,
    low: pd.Series,
    *,
    horizon: int,
    direction: str = "long"
) -> pd.Series:
    """Return fractional adverse excursion from entry over complete future bars.

    Long uses min(low)/entry-1; short uses 1-max(high)/entry. Signed chooses the
    larger absolute downward/upward excursion, with downward winning ties.
    This is entry-relative excursion, not a peak-to-trough drawdown calculation.
    """
    prices, high, low = _target_inputs(
        prices,
        high,
        low
    )
    horizon = _positive_horizon(horizon=horizon)
    direction = _choice(
        value=direction,
        name="direction",
        choices={"long", "short", "signed"}
    )
    maximum, minimum = _future_extremes(
        high=high,
        low=low,
        horizon=horizon
    )
    return _mae_values(
        price=prices,
        max_high=maximum,
        min_low=minimum,
        direction=direction
    ).rename(index=None)


def _mfe_mae_score(
    mfe,
    mae,
    *,
    mode,
    denominator_floor
):
    if mode == "ratio":
        denominator = _positive_denominator(
            values=mae.abs(),
            floor=denominator_floor,
            field="target.denominator_floor"
        )
        return mfe / denominator
    return mfe - mae.abs()


def mfe_mae_score(
    mfe: pd.Series,
    mae: pd.Series,
    *,
    mode: str = "ratio",
    denominator_floor: float = 1e-12
) -> pd.Series:
    """Return MFE/abs(MAE), or MFE-abs(MAE) in difference mode, on aligned labels.

    Ratio denominators must be finite and strictly above denominator_floor.
    Supply matching horizons/directions; no horizon or trade path is inferred.
    """
    mfe, mae = _target_inputs(
        mfe,
        mae
    )
    mode = _choice(
        value=mode,
        name="mode",
        choices={"ratio", "difference"}
    )
    floor = _finite_number(
        value=denominator_floor,
        name="denominator_floor"
    )
    if floor <= 0:
        raise ValueError("denominator_floor must be > 0.")
    return _mfe_mae_score(
        mfe=mfe,
        mae=mae,
        mode=mode,
        denominator_floor=floor
    ).rename(index=None)


def _range_value(
    max_high,
    min_low,
    prices,
    volatility,
    *,
    normalize,
    volatility_floor
):
    future_range = (max_high - min_low).astype(dtype=float)
    if normalize == "price":
        target = future_range / prices.abs().where(cond=prices.abs() > 0.0)
    elif normalize == "volatility":
        target = future_range / _positive_denominator(
            values=volatility,
            floor=volatility_floor,
            field="target.volatility_floor"
        )
    else:
        target = future_range
    return _finite(values=target)


def future_range(
    prices: pd.Series,
    high: pd.Series,
    low: pd.Series,
    *,
    horizon: int,
    normalize: str = "price",
    volatility: pd.Series | None = None,
    volatility_floor: float = 1e-12
) -> pd.Series:
    """Return future max(high)-min(low), normalized by price, volatility, or neither.

    Require complete t+1..t+horizon high/low windows. Price normalization uses
    abs(price[t]); supplied volatility is a decision-time scale in price units.
    Keep the original index and unavailable final horizon as NaN.
    """
    prices, high, low = _target_inputs(
        prices,
        high,
        low
    )
    horizon = _positive_horizon(horizon=horizon)
    normalize = _choice(
        value=normalize,
        name="normalize",
        choices={"price", "volatility", "none"}
    )
    if normalize == "volatility":
        if volatility is None:
            raise ValueError("volatility is required for volatility normalization.")
        prices, volatility = _target_inputs(
            prices,
            volatility
        )
        volatility_floor = _finite_number(
            value=volatility_floor,
            name="volatility_floor"
        )
    maximum, minimum = _future_extremes(
        high=high,
        low=low,
        horizon=horizon
    )
    return _range_value(
        max_high=maximum,
        min_low=minimum,
        prices=prices,
        volatility=volatility,
        normalize=normalize,
        volatility_floor=volatility_floor
    ).rename(index=None)
