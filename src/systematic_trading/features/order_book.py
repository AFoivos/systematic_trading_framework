"""Supplied-level depth arithmetic without order-book state or feed conventions."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from . import flow
from ._validation import _validate_integral_parameter


def _depth_sum_values(sizes: Iterable[float]):
    """Sum levels in their supplied order, retaining scalar adapter precision."""
    return sum(sizes)


def _depth_metrics_values(
    bid_depth,
    ask_depth
):
    signed, total = flow._trade_flow_values(
        buy=bid_depth,
        sell=ask_depth
    )
    denominator = (
        total.where(cond=total > 0.0)
        if isinstance(total, pd.Series)
        else (total if total > 0.0 else np.nan)
    )
    return {
        "bid_depth": bid_depth,
        "ask_depth": ask_depth,
        "signed_depth": signed,
        "total_depth": total,
        "bid_share": bid_depth / denominator,
        "imbalance": signed / denominator,
    }


def _side_depth_values(
    sizes: pd.DataFrame,
    *,
    levels: int | None
) -> pd.Series:
    selected = sizes.iloc[:, :levels].astype(dtype=float).to_numpy(copy=True)
    selected[~np.isfinite(selected) | (selected < 0.0)] = np.nan
    depth = [_depth_sum_values(sizes=row) for row in selected]
    return pd.Series(
        data=depth,
        index=sizes.index,
        dtype="float64"
    ).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )


def book_depth(
    bid_sizes: pd.DataFrame,
    ask_sizes: pd.DataFrame,
    *,
    levels: int | None = None
) -> pd.DataFrame:
    """Return float64 depth totals, bid share and signed imbalance together.

    Each row is one supplied observation and columns are levels in caller-defined
    order. ``levels=None`` uses all columns; a positive integer selects up to the
    first N on each side, independently. The frames must have identical row
    indices, including order and duplicates; column labels need not match. No
    price sorting, time alignment, filling or market-data schema is inferred.

    Outputs are bid_depth, ask_depth, signed_depth=bid-ask, total_depth=bid+ask,
    bid_share=bid/total, and imbalance=signed/total. Size/depth units follow the
    supplied quantities; the two ratios are dimensionless. Negative, missing or
    nonfinite selected sizes make that side's depth and its dependent outputs
    NaN; NaN levels are never skipped. An empty side has zero depth. Zero total
    gives NaN ratios; nonfinite arithmetic results become NaN. Inputs are never
    modified. Supply only levels available at the observation's decision time.
    """
    if not isinstance(bid_sizes, pd.DataFrame) or not isinstance(ask_sizes, pd.DataFrame):
        raise TypeError("bid_sizes and ask_sizes must be pandas DataFrames.")
    if not bid_sizes.index.equals(other=ask_sizes.index):
        raise ValueError("size frames must have identical indices in the same order.")
    if levels is not None:
        levels = _validate_integral_parameter(value=levels, name="levels")
    bid_depth = _side_depth_values(
        sizes=bid_sizes,
        levels=levels
    )
    ask_depth = _side_depth_values(
        sizes=ask_sizes,
        levels=levels
    )
    result = pd.DataFrame(
        data=_depth_metrics_values(
            bid_depth=bid_depth,
            ask_depth=ask_depth
        ),
        index=bid_sizes.index.copy(deep=True)
    )
    result.loc[~np.isfinite(result["total_depth"]), ["bid_share", "imbalance"]] = np.nan
    return result.replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )


__all__ = ["book_depth"]
