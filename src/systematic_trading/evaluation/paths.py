"""Pure relative drawdown/drawup paths with an explicit initial reference."""

from __future__ import annotations

from typing import Literal
import numpy as np
import pandas as pd


def _relative_path(
    values: pd.Series,
    *,
    direction: Literal["down", "up"],
    initial_reference: float | None = None
) -> pd.Series:
    """Own the arithmetic; callers retain conversion, missing and reduction policies."""
    reference = values.cummax() if direction == "down" else values.cummin()
    if initial_reference is not None:
        reference = (
            reference.clip(lower=initial_reference)
            if direction == "down"
            else reference.clip(upper=initial_reference)
        )
    return values / reference - 1.0


def _path(
    values: pd.Series,
    *,
    direction: Literal["down", "up"],
    initial_reference: float | None
) -> pd.Series:
    if not isinstance(values, pd.Series):
        raise TypeError("values must be a pandas Series.")
    if initial_reference is not None:
        if isinstance(initial_reference, bool) or not np.isfinite(float(initial_reference)):
            raise ValueError("initial_reference must be finite when supplied.")
        initial_reference = float(initial_reference)
    return _relative_path(
        values=values.astype(dtype=float),
        direction=direction,
        initial_reference=initial_reference
    )


def drawdown_path(
    values: pd.Series,
    *,
    initial_reference: float | None = None
) -> pd.Series:
    """Return float64 value/running-peak - 1, preserving index, names and missing rows.

    No capital or price floor is inferred. A supplied initial_reference floors the
    running peak explicitly. pandas cummax skips missing observations; zero peaks
    retain NaN/Inf division outcomes. No row is filled, dropped or sorted.
    """
    return _path(
        values=values,
        direction="down",
        initial_reference=initial_reference
    )


def drawup_path(
    values: pd.Series,
    *,
    initial_reference: float | None = None
) -> pd.Series:
    """Return float64 value/running-trough - 1 on the unchanged index.

    A supplied initial_reference caps the running trough; None uses only supplied
    observations. Missing rows and zero-denominator NaN/Inf outcomes remain visible.
    For positive prices the path measures fractional recovery from a past low.
    """
    return _path(
        values=values,
        direction="up",
        initial_reference=initial_reference
    )
