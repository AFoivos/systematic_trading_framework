"""Exposure and turnover calculations on supplied portfolio weights."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TypeVar

import numpy as np
import pandas as pd

_WeightVector = TypeVar(
    "_WeightVector",
    pd.Series,
    np.ndarray
)


def _net_exposure_values(weights: pd.Series | np.ndarray) -> float:
    return float(weights.sum())


def _gross_exposure_values(weights: pd.Series | np.ndarray) -> float:
    return float(np.abs(weights).sum())


def _weight_transition_values(
    weights: _WeightVector,
    previous_weights: _WeightVector
) -> tuple[_WeightVector, float]:
    trades = weights - previous_weights
    turnover = _gross_exposure_values(weights=trades)
    return trades, turnover


def _weight_turnover_values(
    weights: _WeightVector,
    previous_weights: _WeightVector
) -> float:
    _, turnover = _weight_transition_values(
        weights=weights,
        previous_weights=previous_weights
    )
    return turnover


def _group_members(
    assets: pd.Index,
    *,
    group: str,
    asset_to_group: Mapping[Hashable, str],
    stringify_labels: bool = False
) -> list[Hashable]:
    return [
        asset
        for asset in assets
        if asset_to_group.get(str(asset) if stringify_labels else asset) == group
    ]


def _group_gross_exposure_values(
    weights: pd.Series,
    *,
    group: str,
    asset_to_group: Mapping[Hashable, str],
    stringify_labels: bool = False
) -> float:
    members = _group_members(
        assets=weights.index,
        group=group,
        asset_to_group=asset_to_group,
        stringify_labels=stringify_labels
    )
    return _gross_exposure_values(weights=weights.loc[members]) if members else 0.0


def _finite_weights(weights: pd.Series) -> pd.Series:
    if not isinstance(weights, pd.Series):
        raise TypeError("weights must be a pandas Series.")
    if not weights.index.is_unique:
        raise ValueError("weights must have unique asset labels.")
    if pd.api.types.is_complex_dtype(arr_or_dtype=weights.dtype):
        raise ValueError("weights must be real-valued.")

    values = weights.astype(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("weights must be finite.")
    return values


def _aligned_weight_pair(
    weights: pd.Series,
    previous_weights: pd.Series
) -> tuple[pd.Series, pd.Series]:
    current = _finite_weights(weights=weights)
    previous = _finite_weights(weights=previous_weights)
    if not current.index.equals(other=previous.index):
        raise ValueError("weights and previous_weights must have identical asset axes.")
    return current, previous


def weight_exposures(weights: pd.Series) -> dict[str, float]:
    """Measure the signed and absolute exposures of a weight vector.

    Parameters
    ----------
    weights : pandas.Series
        Finite, real, signed asset weights as fractions of equity. Asset
        labels must be unique.

    Returns
    -------
    dict[str, float]
        ``net_exposure`` is the signed sum and ``gross_exposure`` is the sum
        of absolute weights. An empty vector has zero exposure.
    """
    values = _finite_weights(weights=weights)
    net = _net_exposure_values(weights=values)
    gross = _gross_exposure_values(weights=values)
    if not np.isfinite(net) or not np.isfinite(gross):
        raise ValueError("portfolio exposures must be finite.")
    return {"net_exposure": net, "gross_exposure": gross}


def weight_turnover(
    weights: pd.Series,
    previous_weights: pd.Series
) -> float:
    """Calculate two-sided turnover between two supplied weight vectors.

    Parameters
    ----------
    weights, previous_weights : pandas.Series
        Finite, real asset weights in fractions of equity. Both vectors must
        have the same unique asset labels in the same order.

    Returns
    -------
    float
        Sum of absolute weight changes. An exit followed by entry on
        the opposite side contributes both legs. Two empty vectors yield zero.
    """
    current, previous = _aligned_weight_pair(
        weights=weights,
        previous_weights=previous_weights
    )
    turnover = _weight_turnover_values(
        weights=current,
        previous_weights=previous
    )
    if not np.isfinite(turnover):
        raise ValueError("portfolio turnover must be finite.")
    return turnover
