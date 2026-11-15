"""Causal whole-row alignment by explicit observation availability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .time import _elapsed_values


@dataclass(frozen=True)
class AsOfAlignment:
    """Independent values and match metadata on the exact supplied target index.

    ``available_at`` records the selected availability even when stale. ``age``
    is elapsed target-minus-availability time, NaT when unmatched. ``matched``
    distinguishes no predecessor from missing values in a matched source row.
    ``within_tolerance`` is matched and age <= max_age (matched when unlimited).
    Frozen field bindings do not make the contained pandas objects immutable.
    """

    values: pd.DataFrame
    available_at: pd.Series
    age: pd.Series
    matched: pd.Series
    within_tolerance: pd.Series


def _asof_positions(
    available,
    target,
    *,
    allow_exact_matches=True
):
    side = "right" if allow_exact_matches else "left"
    positions = np.asarray(
        a=available.searchsorted(
            target,
            side=side
        ) - 1,
        dtype=np.intp
    )
    positions[target.isna()] = -1
    return positions


def _take_rows(
    source,
    target,
    positions
):
    rows = source.reset_index(drop=True).reindex(labels=positions).copy(deep=True)
    rows.index = target.copy(deep=True)
    return rows


def align_asof(
    source: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    *,
    available_at=None,
    max_age=None,
    allow_exact_matches: bool = True
) -> AsOfAlignment:
    """Select the latest whole source row available at each target timestamp.

    Availability defaults to the source DatetimeIndex. An explicit DatetimeIndex
    is positional; a datetime Series must have the same index as source. Supply
    actual release/close times when event timestamps precede availability.
    Availability must be sorted, unique and non-NaT; nothing is silently sorted
    or deduplicated. Target order, duplicates, name and timezone are preserved.
    Both clocks must be naive or both aware; aware zones may differ.

    Exact matches are included by default, otherwise only strictly earlier rows
    qualify. NaT targets and targets before the first release are unmatched.
    Missing source cells are retained as cells of the selected row, without
    searching earlier rows for nonmissing values. ``max_age`` is an optional
    nonnegative elapsed Timedelta (zero permits only exact matches). Stale values
    are masked, while match metadata remains available. No implicit age limit,
    calendar, filling or market schema is applied. Empty inputs are supported.
    Returns fresh pandas objects; caller inputs are never mutated.
    """
    if not isinstance(source, pd.DataFrame):
        raise TypeError("source must be a DataFrame.")
    if not isinstance(target_index, pd.DatetimeIndex):
        raise TypeError("target_index must be a DatetimeIndex.")
    if not isinstance(allow_exact_matches, (bool, np.bool_)):
        raise TypeError("allow_exact_matches must be boolean.")
    if available_at is None:
        available = source.index
    elif isinstance(available_at, pd.Series):
        if not available_at.index.equals(other=source.index):
            raise ValueError("available_at Series index must equal source.index.")
        if not pd.api.types.is_datetime64_any_dtype(available_at.dtype):
            raise TypeError("available_at Series must contain datetime values.")
        available = pd.DatetimeIndex(data=available_at)
    else:
        available = available_at
    if not isinstance(available, pd.DatetimeIndex):
        raise TypeError("availability must be a DatetimeIndex or datetime Series.")
    if len(available) != len(source):
        raise ValueError("availability must have the same length as source.")
    if (
        available.hasnans
        or available.has_duplicates
        or not available.is_monotonic_increasing
    ):
        raise ValueError("availability must be sorted, unique and non-NaT.")
    if (available.tz is None) != (target_index.tz is None):
        raise ValueError("source availability and target must both be naive or both aware.")
    tolerance = None
    if max_age is not None:
        if isinstance(max_age, (bool, int, float, np.number)) and not isinstance(max_age, np.timedelta64):
            raise TypeError("max_age must specify an elapsed Timedelta, not a bare number.")
        tolerance = pd.Timedelta(max_age)
        if pd.isna(tolerance) or tolerance < pd.Timedelta(0):
            raise ValueError("max_age must be a nonnegative elapsed Timedelta.")
    positions = _asof_positions(
        available=available,
        target=target_index,
        allow_exact_matches=allow_exact_matches
    )
    matched = positions >= 0
    selected = (
        available.take(
            positions,
            allow_fill=True,
            fill_value=pd.NaT
        )
        if len(available)
        else pd.DatetimeIndex(
            data=pd.array(
                [pd.NaT] * len(target_index),
                dtype=available.dtype
            )
        )
    )
    age = _elapsed_values(
        target=target_index,
        reference=selected
    )
    within = (
        matched.copy() if tolerance is None else matched & (age <= tolerance).to_numpy()
    )
    values = _take_rows(
        source=source,
        target=target_index,
        positions=positions
    )
    if tolerance is not None and (~within).any():
        values.loc[~within, :] = np.nan
    index = target_index.copy(deep=True)
    age.index = index.copy(deep=True)
    age.name = "age"
    return AsOfAlignment(
        values=values,
        available_at=pd.Series(
            data=selected.copy(deep=True),
            index=index.copy(deep=True),
            name="available_at"
        ),
        age=age,
        matched=pd.Series(
            data=matched,
            index=index.copy(deep=True),
            name="matched",
            dtype=bool
        ),
        within_tolerance=pd.Series(
            data=within,
            index=index.copy(deep=True),
            name="within_tolerance",
            dtype=bool
        )
    )


__all__ = ["AsOfAlignment", "align_asof"]
