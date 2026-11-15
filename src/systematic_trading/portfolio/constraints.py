"""Individual transformations of supplied portfolio weight vectors."""

from __future__ import annotations

from collections.abc import Hashable, Mapping

import numpy as np
import pandas as pd

from ..features._validation import _finite_real, finite_non_negative
from .weights import (
    _aligned_weight_pair,
    _finite_weights,
    _gross_exposure_values,
    _group_members,
    _net_exposure_values,
    _weight_transition_values,
)

_NET_TOLERANCE = 1e-10


def _clip_weight_bounds_values(
    weights: pd.Series,
    *,
    min_weight: float,
    max_weight: float
) -> pd.Series:
    return weights.clip(
        lower=min_weight,
        upper=max_weight
    )


def _cap_gross_leverage_values(
    weights: pd.Series,
    *,
    max_gross_leverage: float,
    require_finite: bool = False
) -> pd.Series:
    gross = _gross_exposure_values(weights=weights)
    if require_finite and not np.isfinite(gross):
        raise ValueError("gross exposure must be finite.")
    if gross <= max_gross_leverage or gross <= 0.0:
        return weights
    return weights * (max_gross_leverage / gross)


def _cap_group_leverage_values(
    weights: pd.Series,
    *,
    asset_to_group: Mapping[Hashable, str],
    group_max_exposure: Mapping[str, float],
    stringify_labels: bool = False,
    require_finite: bool = False
) -> pd.Series:
    adjusted = weights.copy()
    for group, cap in group_max_exposure.items():
        members = _group_members(
            assets=adjusted.index,
            group=group,
            asset_to_group=asset_to_group,
            stringify_labels=stringify_labels
        )
        if not members:
            continue
        group_weights = adjusted.loc[members]
        capped = _cap_gross_leverage_values(
            weights=group_weights,
            max_gross_leverage=cap,
            require_finite=require_finite
        )
        if capped is not group_weights:
            adjusted.loc[members] = capped
    return adjusted


def _cap_turnover_values(
    weights: pd.Series,
    *,
    previous_weights: pd.Series,
    turnover_limit: float,
    require_finite: bool = False
) -> pd.Series:
    trades, turnover = _weight_transition_values(
        weights=weights,
        previous_weights=previous_weights
    )
    if require_finite and not np.isfinite(turnover):
        raise ValueError("portfolio turnover must be finite.")
    if turnover <= turnover_limit or turnover <= 0.0:
        return weights
    scale = float(turnover_limit / turnover)
    return previous_weights + trades * scale


def _rebalance_net_exposure_values(
    weights: pd.Series,
    *,
    target_net_exposure: float,
    min_weight: float,
    max_weight: float
) -> pd.Series:
    adjusted = weights.copy()
    remaining = float(target_net_exposure - _net_exposure_values(weights=adjusted))
    if abs(remaining) < _NET_TOLERANCE:
        return adjusted

    for _ in range(32):
        if abs(remaining) < _NET_TOLERANCE:
            break
        increasing = remaining > 0.0
        if increasing:
            eligible = adjusted < max_weight - 1e-12
            headroom = max_weight - adjusted[eligible]
        else:
            eligible = adjusted > min_weight + 1e-12
            headroom = adjusted[eligible] - min_weight

        capacity = float(headroom.sum())
        if capacity <= 0.0:
            break
        applied = min(
            abs(remaining),
            capacity
        )
        allocation = headroom / capacity
        if increasing:
            adjusted.loc[eligible] = adjusted.loc[eligible] + allocation * applied
            remaining -= applied
        else:
            adjusted.loc[eligible] = adjusted.loc[eligible] - allocation * applied
            remaining += applied

    return adjusted


def _weight_bounds(
    min_weight: float,
    max_weight: float
) -> tuple[float, float]:
    lower = _finite_real(
        value=min_weight,
        field="min_weight"
    )
    upper = _finite_real(
        value=max_weight,
        field="max_weight"
    )
    if lower > upper:
        raise ValueError("min_weight must be <= max_weight.")
    return lower, upper


def clip_weight_bounds(
    weights: pd.Series,
    *,
    min_weight: float,
    max_weight: float
) -> pd.Series:
    """Clip each asset weight independently to a closed interval.

    Parameters
    ----------
    weights : pandas.Series
        Finite, real weight fractions with unique asset labels.
    min_weight, max_weight : float
        Finite lower and upper weight bounds, in the same units as weights.

    Returns
    -------
    pandas.Series
        Bounded weights with the original index and name.
    """
    values = _finite_weights(weights=weights)
    lower, upper = _weight_bounds(
        min_weight=min_weight,
        max_weight=max_weight
    )
    return _clip_weight_bounds_values(
        weights=values,
        min_weight=lower,
        max_weight=upper
    )


def cap_gross_leverage(
    weights: pd.Series,
    *,
    max_gross_leverage: float
) -> pd.Series:
    """Scale weights proportionally to limit their total gross exposure.

    Parameters
    ----------
    weights : pandas.Series
        Finite, real weight fractions with unique asset labels.
    max_gross_leverage : float
        Finite nonnegative bound on the sum of absolute weights.

    Returns
    -------
    pandas.Series
        Weights scaled by the cap divided by gross exposure when the cap
        binds, with the original index and name.
    """
    values = _finite_weights(weights=weights)
    cap = finite_non_negative(
        value=max_gross_leverage,
        field="max_gross_leverage"
    )
    return _cap_gross_leverage_values(
        weights=values,
        max_gross_leverage=cap,
        require_finite=True
    )


def cap_group_leverage(
    weights: pd.Series,
    *,
    asset_to_group: Mapping[Hashable, str],
    group_max_exposure: Mapping[str, float]
) -> pd.Series:
    """Limit gross exposure independently for each supplied group.

    Parameters
    ----------
    weights : pandas.Series
        Finite, real weight fractions with unique asset labels.
    asset_to_group : mapping
        Maps original asset labels to group names. Assets may be ungrouped.
    group_max_exposure : mapping
        Maps group names to finite nonnegative gross exposure caps.

    Returns
    -------
    pandas.Series
        Weights in each capped group are scaled proportionally when its cap
        binds. Assets outside capped groups keep their input weights.
    """
    values = _finite_weights(weights=weights)
    caps = {
        group: finite_non_negative(
            value=cap,
            field=f"group_max_exposure[{group!r}]"
        )
        for group, cap in group_max_exposure.items()
    }
    return _cap_group_leverage_values(
        weights=values,
        asset_to_group=asset_to_group,
        group_max_exposure=caps,
        require_finite=True
    )


def cap_weight_turnover(
    weights: pd.Series,
    *,
    previous_weights: pd.Series,
    turnover_limit: float
) -> pd.Series:
    """Limit two-sided turnover by interpolating between two weight vectors.

    Parameters
    ----------
    weights, previous_weights : pandas.Series
        Finite, real target and previous weight fractions, on identical
        unique asset axes.
    turnover_limit : float
        Finite nonnegative cap on the sum of absolute weight changes.

    Returns
    -------
    pandas.Series
        Target weights when feasible. Otherwise, previous weights plus the
        proposed trades times the cap divided by proposed turnover. The
        result uses the target's index and name.
    """
    target, previous = _aligned_weight_pair(
        weights=weights,
        previous_weights=previous_weights
    )
    limit = finite_non_negative(
        value=turnover_limit,
        field="turnover_limit"
    )
    capped = _cap_turnover_values(
        weights=target,
        previous_weights=previous,
        turnover_limit=limit,
        require_finite=True
    )
    capped.index = target.index
    capped.name = target.name
    return capped


def rebalance_net_exposure(
    weights: pd.Series,
    *,
    target_net_exposure: float,
    min_weight: float,
    max_weight: float
) -> pd.Series:
    """Adjust total signed exposure within uniform per-asset bounds.

    Parameters
    ----------
    weights : pandas.Series
        Finite, real weight fractions with unique asset labels. Input weights
        must lie within the supplied bounds.
    target_net_exposure : float
        Desired finite sum of the signed weights.
    min_weight, max_weight : float
        Finite lower and upper weight bounds.

    Returns
    -------
    pandas.Series
        Weights adjusted in proportion to each asset's available headroom
        in the required direction. Raises ValueError when the target cannot
        be reached within an absolute tolerance of 1e-10.
    """
    values = _finite_weights(weights=weights)
    target = _finite_real(
        value=target_net_exposure,
        field="target_net_exposure"
    )
    lower, upper = _weight_bounds(
        min_weight=min_weight,
        max_weight=max_weight
    )
    if (values < lower).any() or (values > upper).any():
        raise ValueError("input weights must lie within the supplied bounds.")

    adjusted = _rebalance_net_exposure_values(
        weights=values,
        target_net_exposure=target,
        min_weight=lower,
        max_weight=upper
    )
    if not np.isfinite(adjusted).all():
        raise ValueError("adjusted weights must be finite.")
    adjusted = _clip_weight_bounds_values(
        weights=adjusted,
        min_weight=lower,
        max_weight=upper
    )
    net = _net_exposure_values(weights=adjusted)
    if not np.isfinite(net) or abs(net - target) > _NET_TOLERANCE:
        raise ValueError("target_net_exposure is unreachable within the bounds.")
    return adjusted
