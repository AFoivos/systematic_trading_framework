"""Internal positional windows and numeric policies for future-derived targets."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd


def _numeric_series(
    values: pd.Series,
    *,
    name: str
) -> pd.Series:
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a pandas Series.")
    return values.astype(dtype=float)


def _positive_horizon(horizon: int) -> int:
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon <= 0:
        raise ValueError("horizon must be a positive integer observation count.")
    return int(horizon)


def _finite_number(
    value: float,
    *,
    name: str
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def _future_window(
    values: pd.Series,
    horizon: int,
    *,
    prefix: str = "step"
) -> pd.DataFrame:
    return pd.concat(
        objs=[
            values.astype(dtype=float).shift(periods=-step).rename(index=f"{prefix}_{step}")
            for step in range(
                1,
                horizon + 1
            )
        ],
        axis=1
    )


def _forward_price_return(
    prices: pd.Series,
    *,
    horizon: int,
    log: bool,
    mask_invalid: bool = True
) -> pd.Series:
    future_price = prices.shift(periods=-horizon)
    if mask_invalid:
        valid = prices.notna() & future_price.notna() & (prices != 0.0)
        if log:
            valid = valid & (prices > 0.0) & (future_price > 0.0)
        prices = prices.where(cond=valid)
        future_price = future_price.where(cond=valid)
    ratio = future_price / prices
    return np.log(ratio) if log else ratio - 1.0


def _aggregate_future_returns(
    steps: pd.DataFrame,
    *,
    log: bool
) -> pd.Series:
    valid = steps.notna().all(axis=1)
    out = pd.Series(
        data=np.nan,
        index=steps.index,
        dtype=float
    )
    if bool(valid.any()):
        if log:
            values = steps.loc[valid].sum(axis=1)
        else:
            values = (1.0 + steps.loc[valid]).prod(axis=1) - 1.0
        out.loc[valid] = values.astype(dtype=float)
    return out


def _future_volatility(
    steps: pd.DataFrame,
    *,
    ddof: int,
    annualization_factor: float | None
) -> pd.Series:
    valid = steps.notna().all(axis=1)
    out = pd.Series(
        data=np.nan,
        index=steps.index,
        dtype=float
    )
    if bool(valid.any()):
        values = steps.loc[valid].std(
            axis=1,
            ddof=ddof
        ).astype(dtype=float)
        if annualization_factor is not None:
            values = values * float(np.sqrt(annualization_factor))
        out.loc[valid] = values
    return out


def _finite(values: pd.Series) -> pd.Series:
    return values.astype(dtype=float).where(cond=np.isfinite(values.astype(dtype=float))).astype(dtype=float)


def _positive_denominator(
    values: pd.Series,
    *,
    floor: float,
    field: str
) -> pd.Series:
    if floor <= 0.0:
        raise ValueError(f"{field} must be > 0.")
    denom = pd.to_numeric(
        arg=values,
        errors="coerce"
    ).astype(dtype=float)
    return denom.where(cond=np.isfinite(denom) & (denom > floor)).astype(dtype=float)


def _volatility_normalizer(
    prices: pd.Series,
    volatility: pd.Series,
    *,
    volatility_floor: float
) -> pd.Series:
    if volatility_floor <= 0.0:
        raise ValueError("target.volatility_floor must be > 0.")
    normalizer = volatility / prices.abs()
    return normalizer.where(cond=np.isfinite(normalizer) & (normalizer > volatility_floor)).astype(dtype=float)


def _target_inputs(*values: pd.Series) -> tuple[pd.Series, ...]:
    series = tuple(
        _numeric_series(
            values=v,
            name="input"
        ) for v in values
    )
    if any(not v.index.equals(other=series[0].index) for v in series[1:]):
        raise ValueError("inputs must have identical indices in the same order.")
    return series


def _choice(
    value: str,
    *,
    name: str,
    choices: set[str]
) -> str:
    if value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}.")
    return value
