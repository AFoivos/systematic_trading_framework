"""Trailing second-moment, semivariance and jump-variation calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ._rolling import rolling_values
from ._validation import _aligned, positive_int, finite_non_negative


def _squared_return_values(returns: pd.Series) -> pd.Series:
    return returns.pow(other=2)


def _realized_variance_values(
    squared_returns: pd.Series,
    *,
    window: int
) -> pd.Series:
    return rolling_values(
        series=squared_returns,
        statistic="sum",
        window=window,
        min_periods=window
    )


def _realized_volatility_values(variance: pd.Series) -> pd.Series:
    return np.sqrt(variance)


def _semivariance_values(
    returns: pd.Series,
    squared_returns: pd.Series,
    *,
    window: int,
    eps: float,
    strict_missing: bool = False
) -> dict[str, pd.Series]:
    positive = squared_returns.where(
        cond=returns > 0.0,
        other=0.0
    )
    negative = squared_returns.where(
        cond=returns < 0.0,
        other=0.0
    )
    if strict_missing:
        available = np.isfinite(returns) & np.isfinite(squared_returns)
        positive, negative = positive.where(cond=available), negative.where(cond=available)
    positive = rolling_values(
        series=positive,
        statistic="mean",
        window=window,
        min_periods=window
    )
    negative = rolling_values(
        series=negative,
        statistic="mean",
        window=window,
        min_periods=window
    )
    return {
        "positive": positive,
        "negative": negative,
        "imbalance": (positive - negative) / (positive + negative + eps),
    }


def _variation_values(
    squared_returns: pd.Series,
    absolute_returns: pd.Series,
    *,
    window: int,
    eps: float
) -> dict[str, pd.Series]:
    variance = _realized_variance_values(
        squared_returns=squared_returns,
        window=window
    )
    volatility = _realized_volatility_values(variance=variance)
    products = absolute_returns * absolute_returns.shift(periods=1)
    bipower = (np.pi / 2.0) * rolling_values(
        series=products,
        statistic="sum",
        window=window,
        min_periods=window
    )
    jump = (variance - bipower).clip(lower=0.0)
    return {
        "realized_variance": variance,
        "realized_volatility": volatility,
        "bipower_variation": bipower,
        "jump_variation": jump,
        "jump_share": jump / (variance + eps),
    }


def _public_intermediate(
    returns: pd.Series,
    supplied: pd.Series | None,
    *,
    squared: bool
) -> pd.Series:
    if supplied is None:
        value = _squared_return_values(returns=returns) if squared else returns.abs()
    else:
        _aligned(returns, supplied)
        value = supplied.astype(dtype=float)
    return value.where(cond=np.isfinite(value) & value.ge(other=0.0) & returns.notna())


def realized_semivariance(
    returns: pd.Series,
    *,
    window: int,
    eps: float = 0.0,
    squared_returns: pd.Series | None = None
) -> pd.DataFrame:
    """Return float64 positive/negative zero-centered second moments and imbalance.

    Mean r²*I(r>0) and r²*I(r<0) over the entire complete trailing window, not
    over each sign's count. Imbalance is (positive-negative)/(positive+negative+eps).
    Missing/nonfinite inputs invalidate both legs' affected windows. Zero moments
    and eps=0 leave imbalance NaN. Supplied squared_returns must correspond to the
    same observations/index and are reused without recomputing or verifying r².
    No demeaning, annualization, filling or row removal is performed.
    """
    _aligned(returns)
    window = positive_int(
        value=window,
        field="window"
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    values = returns.astype(dtype=float).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    squared = _public_intermediate(
        returns=values,
        supplied=squared_returns,
        squared=True
    )
    return pd.DataFrame(
        data=_semivariance_values(
            returns=values,
            squared_returns=squared,
            window=window,
            eps=eps,
            strict_missing=True
        ),
        index=returns.index
    )


def realized_variation_components(
    returns: pd.Series,
    *,
    window: int,
    eps: float = 0.0,
    squared_returns: pd.Series | None = None,
    absolute_returns: pd.Series | None = None
) -> pd.DataFrame:
    """Return realized variance/volatility, bipower, jump variation and jump share.

    RV=sum(r²); volatility=sqrt(RV), not standard deviation or RMS. Bipower is
    pi/2*sum(abs(r[t])*abs(r[t-1])) over window products, requiring one extra
    observation. Jump=max(RV-bipower,0); share=jump/(RV+eps). No finite-sample or
    annualization factor is inferred. Outputs are float64 on the full index;
    incomplete/nonfinite windows remain unavailable in dependent fields. Optional
    squared/absolute returns reuse caller intermediates with identical indices;
    the caller ensures they correspond to returns. No future observation is used.
    """
    _aligned(returns)
    window = positive_int(
        value=window,
        field="window"
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    values = returns.astype(dtype=float).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
    squared = _public_intermediate(
        returns=values,
        supplied=squared_returns,
        squared=True
    )
    absolute = _public_intermediate(
        returns=values,
        supplied=absolute_returns,
        squared=False
    )
    return pd.DataFrame(
        data=_variation_values(
            squared_returns=squared,
            absolute_returns=absolute,
            window=window,
            eps=eps
        ),
        index=returns.index
    )
