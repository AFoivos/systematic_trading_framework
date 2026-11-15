"""Benchmark-relative labels using supplied forward returns and causal beta values."""

from __future__ import annotations
import pandas as pd
from ._common import _target_inputs


def _excess_return(
    asset,
    benchmark
):
    return asset - benchmark


def _residual_return(
    asset,
    benchmark,
    beta
):
    return asset - beta * benchmark


def excess_return(
    asset_forward_returns: pd.Series,
    benchmark_forward_returns: pd.Series
) -> pd.Series:
    """Subtract benchmark forward return from asset forward return on identical indices.

    Supply matching horizons and simple/log units. Both inputs are future labels;
    this function does not fetch benchmark data or infer its availability.
    """
    asset, benchmark = _target_inputs(
        asset_forward_returns,
        benchmark_forward_returns
    )
    return _excess_return(
        asset=asset,
        benchmark=benchmark
    ).rename(index=None)


def residual_return(
    asset_forward_returns: pd.Series,
    benchmark_forward_returns: pd.Series,
    beta: pd.Series
) -> pd.Series:
    """Return asset_forward-beta[t]*benchmark_forward without an intercept term.

    Beta must be estimated using observations available by t, or training-only
    state, and supplied on the same index. No beta is fitted here. This differs
    from a feature residual that also subtracts alpha. Preserve float64 precision.
    """
    asset, benchmark, beta = _target_inputs(
        asset_forward_returns,
        benchmark_forward_returns,
        beta
    )
    return _residual_return(
        asset=asset,
        benchmark=benchmark,
        beta=beta
    ).rename(index=None)
