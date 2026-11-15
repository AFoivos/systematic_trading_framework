"""Compose supplied future outcomes with explicit risk scales and penalties."""

from __future__ import annotations
import pandas as pd
from ._common import (
    _finite_number,
    _positive_denominator,
    _target_inputs,
    _volatility_normalizer,
)


def _scale(
    values,
    denominator
):
    return values / denominator


def volatility_normalized_return(
    forward_returns: pd.Series,
    prices: pd.Series,
    volatility: pd.Series,
    *,
    floor: float = 1e-12
) -> pd.Series:
    """Divide supplied future returns by volatility/abs(price) observed at decision time.

    Inputs must share the full index. Volatility is in price units (e.g. ATR),
    returns in fractional or log units as declared by the caller. Nonfinite or
    nonpositive normalizers at or below floor yield NaN. No volatility is fitted.
    """
    values, prices, volatility = _target_inputs(
        forward_returns,
        prices,
        volatility
    )
    floor = _finite_number(
        value=floor,
        name="floor"
    )
    return _scale(
        values=values,
        denominator=_volatility_normalizer(
            prices=prices,
            volatility=volatility,
            volatility_floor=floor
        )
    ).rename(index=None)


def risk_adjusted_return(
    forward_returns: pd.Series,
    future_volatility: pd.Series,
    *,
    floor: float = 1e-12
) -> pd.Series:
    """Divide supplied future returns by supplied future return std; this is a label.

    Require aligned indices and a positive finite denominator above floor.
    The caller constructs the matching future horizon; this function does not
    infer a horizon, annualization or return convention.
    """
    values, volatility = _target_inputs(
        forward_returns,
        future_volatility
    )
    floor = _finite_number(
        value=floor,
        name="floor"
    )
    return _scale(
        values=values,
        denominator=_positive_denominator(
            values=volatility,
            floor=floor,
            field="floor"
        )
    ).rename(index=None)


def r_multiple_return(
    forward_returns: pd.Series,
    prices: pd.Series,
    volatility: pd.Series,
    *,
    atr_multiple: float = 2.0,
    floor: float = 1e-12
) -> pd.Series:
    """Scale supplied future returns by atr_multiple * volatility/abs(price).

    This is a horizon-end label, without stop/target execution or trade simulation.
    Return an unnamed float Series, preserving missing outcomes and the full index.
    """
    values, prices, volatility = _target_inputs(
        forward_returns,
        prices,
        volatility
    )
    multiple = _finite_number(
        value=atr_multiple,
        name="atr_multiple"
    )
    if multiple <= 0:
        raise ValueError("atr_multiple must be > 0.")
    floor = _finite_number(
        value=floor,
        name="floor"
    )
    denom = multiple * _volatility_normalizer(
        prices=prices,
        volatility=volatility,
        volatility_floor=floor
    )
    return _scale(
        values=values,
        denominator=denom
    ).rename(index=None)


def _downside_adjusted_return(
    values,
    mae,
    *,
    penalty_lambda
):
    return values - penalty_lambda * mae.abs()


def downside_adjusted_return(
    forward_returns: pd.Series,
    mae: pd.Series,
    *,
    penalty_lambda: float = 1.0
) -> pd.Series:
    """Subtract penalty_lambda * abs(MAE) from supplied directional future returns.

    Supply matching horizons, direction and fractional units. No stop execution
    or volatility normalization is inferred; both inputs contain future labels.
    """
    values, mae = _target_inputs(
        forward_returns,
        mae
    )
    penalty = _finite_number(
        value=penalty_lambda,
        name="penalty_lambda"
    )
    if penalty < 0:
        raise ValueError("penalty_lambda must be >= 0.")
    return _downside_adjusted_return(
        values=values,
        mae=mae,
        penalty_lambda=penalty
    ).rename(index=None)
