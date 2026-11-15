"""Pointwise candle geometry from supplied OHLC, without market-data preparation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ._validation import _aligned, finite_non_negative
from .normalizations import _range_span, _range_fraction, _fraction, _centered_location


def _wick_values(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series
) -> tuple[pd.Series, pd.Series]:
    body_endpoints = pd.concat(
        objs=[open_, close],
        axis=1
    )
    return high - body_endpoints.max(axis=1), body_endpoints.min(axis=1) - low


def _candle_values(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series
) -> dict[str, pd.Series]:
    upper, lower = _wick_values(
        open_=open_,
        high=high,
        low=low,
        close=close
    )
    return {
        "range": _range_span(
            high=high,
            low=low
        ),
        "body": close - open_,
        "upper_wick": upper,
        "lower_wick": lower,
        "close_from_low": close - low,
    }


def candle_geometry(
    open: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    eps: float = 0.0
) -> pd.DataFrame:
    """Return raw range/body/wicks, their ratios, close_location and pressure.

    All inputs are numeric Series with identical indices; outputs are float64.
    body is signed close-open; body_ratio uses abs(body). Wicks are high-max(open,
    close) and min(open,close)-low. Ratios use range=high-low only when range>eps.
    close_location=(close-low)/range; pressure=2*close_location-1. Raw geometry
    remains visible even for nonphysical finite OHLC; nothing is clipped or
    repaired. Missing/nonfinite observations/results invalidate dependent fields;
    both open and close are required for either wick. Flat ranges give missing
    ratios, without an epsilon floor. OHLC is available only when the caller's
    candle has completed; no resampling, temporal alignment or future input is used.
    """
    _aligned(
        open,
        high,
        low,
        close
    )
    eps = finite_non_negative(
        value=eps,
        field="eps"
    )
    open_, high, low, close = tuple(
        value.astype(dtype=float).replace(
            to_replace=[np.inf, -np.inf],
            value=np.nan
        )
        for value in (open, high, low, close)
    )
    raw = _candle_values(
        open_=open_,
        high=high,
        low=low,
        close=close
    )
    endpoints_available = open_.notna() & close.notna()
    raw["upper_wick"] = raw["upper_wick"].where(cond=endpoints_available)
    raw["lower_wick"] = raw["lower_wick"].where(cond=endpoints_available)
    span = raw["range"].where(cond=np.isfinite(raw["range"]) & raw["range"].gt(other=eps))
    location = _range_fraction(
        value=close,
        high=high,
        low=low,
        span=span,
        offset=raw["close_from_low"]
    )
    result = {name: raw[name] for name in ("range", "body", "upper_wick", "lower_wick")}
    result.update(
        {
            "body_ratio": _fraction(
                numerator=raw["body"].abs(),
                denominator=span
            ),
            "upper_wick_ratio": _fraction(
                numerator=raw["upper_wick"],
                denominator=span
            ),
            "lower_wick_ratio": _fraction(
                numerator=raw["lower_wick"],
                denominator=span
            ),
            "close_location": location,
            "pressure": _centered_location(location=location),
        }
    )
    return pd.DataFrame(
        data=result,
        index=open_.index
    ).replace(
        to_replace=[np.inf, -np.inf],
        value=np.nan
    )
