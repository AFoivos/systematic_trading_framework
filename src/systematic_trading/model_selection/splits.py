"""Positional chronological folds, pre-test purging, and historical embargoes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimeSplit:
    """
    Represent one chronological train/test fold with both scalar boundaries and the exact numpy
    indices used by the time-aware evaluation routines.
    """

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int
    train_idx: np.ndarray
    test_idx: np.ndarray


def _require_positive_int(
    name: str,
    value: int
) -> None:
    """
    Raise ValueError unless the supplied value is an integer greater than zero, using
    name to identify the invalid setting.
    """
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _require_non_negative_int(
    name: str,
    value: int
) -> None:
    """
    Raise ValueError unless the supplied value is an integer greater than or equal to
    zero.
    """
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0.")


def _exclude_blocked_ranges(
    train_idx: np.ndarray,
    *,
    blocked_ranges: list[tuple[int, int]]
) -> np.ndarray:
    """
    Remove embargoed intervals from a candidate train index so later folds cannot silently reuse
    rows that were intentionally excluded after earlier test windows.
    """
    arr = np.asarray(
        a=train_idx,
        dtype=int
    )
    if arr.size == 0 or not blocked_ranges:
        return arr

    keep_mask = np.ones(
        arr.shape,
        dtype=bool
    )
    for start, end in blocked_ranges:
        if end <= start:
            continue
        keep_mask &= ~((arr >= int(start)) & (arr < int(end)))
    return arr[keep_mask]


def time_split_indices(
    n_samples: int,
    train_frac: float = 0.7
) -> list[TimeSplit]:
    """
    Return one chronological train/test split using floor(n_samples * train_frac) as the
    boundary. Index arrays are positional and half-open; invalid fractions or empty
    partitions raise ValueError.
    """
    if not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError("n_samples must be an integer >= 2.")
    if not isinstance(train_frac, float) or not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0,1).")

    split_idx = int(n_samples * train_frac)
    if split_idx <= 0 or split_idx >= n_samples:
        raise ValueError("Invalid train_frac produced an empty train or test split.")

    train_idx = np.arange(
        0,
        split_idx,
        dtype=int
    )
    test_idx = np.arange(
        split_idx,
        n_samples,
        dtype=int
    )
    return [
        TimeSplit(
            fold=0,
            train_start=0,
            train_end=split_idx,
            test_start=split_idx,
            test_end=n_samples,
            train_idx=train_idx,
            test_idx=test_idx
        )
    ]


def walk_forward_split_indices(
    n_samples: int,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    expanding: bool = True,
    max_folds: int | None = None
) -> list[TimeSplit]:
    """
    Build expanding or rolling chronological folds with the requested train, test, step,
    and fold limits. Delegate to the purged splitter with purge and embargo both set to
    zero.
    """
    return purged_walk_forward_split_indices(
        n_samples=n_samples,
        train_size=train_size,
        test_size=test_size,
        step_size=step_size,
        purge_bars=0,
        embargo_bars=0,
        expanding=expanding,
        max_folds=max_folds
    )


def purged_walk_forward_split_indices(
    n_samples: int,
    train_size: int,
    test_size: int,
    step_size: int | None = None,
    purge_bars: int = 0,
    embargo_bars: int = 0,
    expanding: bool = True,
    max_folds: int | None = None
) -> list[TimeSplit]:
    """
    Build chronological folds with a pre-test purge and exclusions for embargo intervals
    recorded after earlier tests. Train and test arrays use positional indices;
    expanding controls the training origin and max_folds limits emitted folds.
    """
    if not isinstance(n_samples, int) or n_samples < 2:
        raise ValueError("n_samples must be an integer >= 2.")
    _require_positive_int(name="train_size", value=train_size)
    _require_positive_int(name="test_size", value=test_size)
    if step_size is None:
        step_size = test_size
    _require_positive_int(name="step_size", value=step_size)
    _require_non_negative_int(name="purge_bars", value=purge_bars)
    _require_non_negative_int(name="embargo_bars", value=embargo_bars)
    if max_folds is not None:
        _require_positive_int(name="max_folds", value=max_folds)
    if train_size >= n_samples:
        raise ValueError("train_size must be < n_samples.")

    splits: list[TimeSplit] = []
    embargoed_train_ranges: list[tuple[int, int]] = []
    fold = 0
    test_start = train_size

    while test_start < n_samples:
        test_end = min(
            n_samples,
            test_start + test_size
        )
        if test_end <= test_start:
            break

        train_end = test_start - purge_bars
        if train_end <= 0:
            test_start += step_size
            continue

        if expanding:
            train_start = 0
        else:
            train_start = max(
                0,
                train_end - train_size
            )

        if train_end <= train_start:
            test_start += step_size
            continue

        train_idx = np.arange(
            train_start,
            train_end,
            dtype=int
        )
        train_idx = _exclude_blocked_ranges(
            train_idx=train_idx,
            blocked_ranges=embargoed_train_ranges
        )
        test_idx = np.arange(
            test_start,
            test_end,
            dtype=int
        )

        if train_idx.size > 0 and test_idx.size > 0:
            splits.append(
                TimeSplit(
                    fold=fold,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    train_idx=train_idx,
                    test_idx=test_idx
                )
            )
            fold += 1
            if max_folds is not None and fold >= max_folds:
                break

        if embargo_bars > 0:
            embargo_start = test_end
            embargo_end = min(
                n_samples,
                test_end + embargo_bars
            )
            if embargo_end > embargo_start:
                embargoed_train_ranges.append((embargo_start, embargo_end))

        if test_end >= n_samples:
            break
        test_start += step_size

    if not splits:
        raise ValueError("No valid folds produced. Check train/test/purge/embargo settings.")

    return splits


def trim_train_indices_for_horizon(
    train_idx: np.ndarray,
    test_start: int,
    target_horizon: int
) -> np.ndarray:
    """
    Trim training indices so forward-looking labels cannot overlap the test window.

    For a forward target with horizon ``h``, the label at row ``t`` depends on data up to
    ``t + h``. Therefore, training rows must satisfy ``t < test_start - h``.
    """
    if not isinstance(test_start, int) or test_start <= 0:
        raise ValueError("test_start must be a positive integer.")
    _require_positive_int(name="target_horizon", value=target_horizon)

    arr = np.asarray(
        a=train_idx,
        dtype=int
    )
    if arr.size == 0:
        return arr

    cutoff = test_start - target_horizon
    if cutoff <= 0:
        return np.asarray(
            a=[],
            dtype=int
        )
    return arr[arr < cutoff]


def assert_no_forward_label_leakage(
    train_idx: np.ndarray,
    test_start: int,
    target_horizon: int
) -> None:
    """
    Ensure train indices are safe for forward labels of length ``target_horizon``.
    """
    if not isinstance(test_start, int) or test_start <= 0:
        raise ValueError("test_start must be a positive integer.")
    _require_positive_int(name="target_horizon", value=target_horizon)

    arr = np.asarray(
        a=train_idx,
        dtype=int
    )
    if arr.size == 0:
        return

    boundary = test_start - target_horizon
    if int(arr.max()) >= boundary:
        raise ValueError(
            "Forward-label leakage detected: train indices overlap with the test window "
            f"for target_horizon={target_horizon}."
        )


__all__ = [
    "TimeSplit",
    "time_split_indices",
    "walk_forward_split_indices",
    "purged_walk_forward_split_indices",
    "trim_train_indices_for_horizon",
    "assert_no_forward_label_leakage",
]
