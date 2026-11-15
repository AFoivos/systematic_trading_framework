"""Pointwise quote arithmetic with explicit price references and spread units."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import pandas as pd
from ._validation import _aligned, finite_non_negative
from . import flow


def _midpoint_values(
    bid: pd.Series,
    ask: pd.Series
) -> pd.Series:
    return (bid + ask) / 2.0


_Quote = TypeVar(
    "_Quote",
    float,
    pd.Series
)


def _spread_values(
    bid: _Quote,
    ask: _Quote
) -> _Quote:
    return ask - bid


def _spread_fraction_values(
    spread: pd.Series,
    reference: pd.Series
) -> pd.Series:
    return spread / reference


def _spread_bps_values(
    spread: pd.Series,
    reference: pd.Series,
    *,
    fraction: pd.Series | None = None,
    scale_first: bool = False
) -> pd.Series:
    """Keep multiplication order explicit where old consumers scale before division."""
    if scale_first:
        return 10_000.0 * spread / reference
    if fraction is None:
        fraction = _spread_fraction_values(
            spread=spread,
            reference=reference
        )
    return fraction * 10_000.0


def _finite_quote_values(values: pd.Series) -> pd.Series:
    return values.astype(dtype=float).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )


def quote_midpoint(
    bid: pd.Series,
    ask: pd.Series
) -> pd.Series:
    """Return float64 (bid+ask)/2 on the supplied, identical indices.

    Missing/nonfinite inputs or arithmetic results yield NaN. Crossed or negative
    finite prices are not swapped, rejected or repaired. Inputs must describe the
    observations the caller intends to combine. Fieldwise OHLC midpoints do not
    reconstruct extrema of an unobserved intrabar midpoint path.
    """
    _aligned(bid, ask)
    return _finite_quote_values(
        values=_midpoint_values(
            bid=_finite_quote_values(values=bid),
            ask=_finite_quote_values(values=ask)
        )
    ).rename(index="mid")


def quote_metrics(
    bid: pd.Series,
    ask: pd.Series,
    *,
    mid: pd.Series | None = None,
    eps: float = 0.0
) -> pd.DataFrame:
    """Return float64 mid, spread_absolute, spread_fraction and spread_bps together.

    spread_absolute means ask-bid in price units, including negative crossed-quote
    spreads; it does not take an absolute value. Fraction divides by mid; bps is
    fraction*10000. A supplied mid is the explicit normalization reference and is
    not recomputed or checked against the arithmetic midpoint. All Series must
    have identical indices. abs(mid)<=eps makes only normalized outputs NaN.
    Missing/nonfinite inputs/results stay unavailable in dependent fields. No
    schema, positivity gate, quote repair, filling or timing alignment is imposed.
    """
    _aligned(
        bid,
        ask,
        *(() if mid is None else (mid,))
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    bid_values, ask_values = _finite_quote_values(values=bid), _finite_quote_values(values=ask)
    reference = (
        _midpoint_values(
            bid=bid_values,
            ask=ask_values
        )
        if mid is None
        else _finite_quote_values(values=mid)
    )
    reference = _finite_quote_values(values=reference)
    spread = _finite_quote_values(
        values=_spread_values(
            bid=bid_values,
            ask=ask_values
        )
    )
    denominator = reference.where(cond=reference.abs() > eps)
    fraction = _spread_fraction_values(
        spread=spread,
        reference=denominator
    )
    bps = _spread_bps_values(
        spread=spread,
        reference=denominator,
        fraction=fraction
    )
    return pd.DataFrame(
        data={
            "mid": reference,
            "spread_absolute": spread,
            "spread_fraction": fraction,
            "spread_bps": bps,
        },
        index=bid.index
    ).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )


def _microprice_values(
    bid,
    ask,
    bid_size,
    ask_size,
    *,
    total_size=None
):
    total = (
        flow._total_flow_values(
            buy=bid_size,
            sell=ask_size
        )
        if total_size is None
        else total_size
    )
    return (ask * bid_size + bid * ask_size) / total


def microprice(
    bid: pd.Series,
    ask: pd.Series,
    bid_size: pd.Series,
    ask_size: pd.Series,
    *,
    total_size: pd.Series | None = None,
    eps: float = 0.0
) -> pd.Series:
    """Return float64 opposite-size-weighted top-of-book price on the input index.

    Compute (ask*bid_size + bid*ask_size)/total_size. Without a supplied total,
    use bid_size+ask_size once. A supplied total is an explicit normalization
    reference, never recomputed or checked against the component sum. Reuse
    ``book_depth(..., levels=1).total_depth`` when those totals already exist.

    All inputs must be numeric Series with identical indices and order, including
    duplicates. Sizes must be finite/nonnegative; missing/nonfinite prices or
    sizes make the result NaN. Total must be finite and >eps (finite eps>=0),
    otherwise the result is NaN. Nonfinite arithmetic results also become NaN.
    Finite crossed/negative prices are not repaired, sorted or rejected. No
    midpoint fallback, filling, session policy or external state is inferred.
    Price units follow bid/ask; inputs must be available at decision time and
    are never modified.
    """
    _aligned(
        bid,
        ask,
        bid_size,
        ask_size,
        *(() if total_size is None else (total_size,))
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    bid_values, ask_values = _finite_quote_values(values=bid), _finite_quote_values(values=ask)
    bid_quantity, ask_quantity = _finite_quote_values(values=bid_size), _finite_quote_values(values=ask_size)
    bid_quantity = bid_quantity.where(cond=bid_quantity >= 0.0)
    ask_quantity = ask_quantity.where(cond=ask_quantity >= 0.0)
    total = (
        flow._total_flow_values(
            buy=bid_quantity,
            sell=ask_quantity
        )
        if total_size is None
        else _finite_quote_values(values=total_size)
    )
    denominator = total.where(cond=np.isfinite(total) & (total > eps))
    result = _microprice_values(
        bid=bid_values,
        ask=ask_values,
        bid_size=bid_quantity,
        ask_size=ask_quantity,
        total_size=denominator
    )
    return _finite_quote_values(values=result).rename(index="microprice")
