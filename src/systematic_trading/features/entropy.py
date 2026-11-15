"""Histogram and ordinal-pattern entropy with explicit window and tie conventions."""

from __future__ import annotations

from numbers import Integral
from math import factorial
import numpy as np
import pandas as pd
from ._validation import _aligned, positive_int, positive_float
from ._rolling import rolling_values


def _shannon_entropy_entropy(
    values: np.ndarray,
    *,
    bins: int,
    normalize: bool
) -> float:
    series = np.asarray(
        a=values,
        dtype=float
    )
    if not np.isfinite(series).all():
        return np.nan
    counts, _ = np.histogram(
        a=series,
        bins=bins
    )
    counts = counts[counts > 0]
    if counts.size == 0:
        return np.nan
    probabilities = counts / counts.sum()
    entropy = float(-np.sum(a=probabilities * np.log(probabilities)))
    if normalize:
        entropy /= float(np.log(bins))
    return entropy


def _shannon_entropy_validate_window(
    window: int,
    *,
    name: str
) -> None:
    if isinstance(window, bool) or not isinstance(window, Integral) or window <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _kernel_shannon_entropy(
    *,
    _input_source_col,
    bins,
    normalize,
    resolved_mode,
    window
):
    source = _input_source_col.astype(dtype=float)
    if resolved_mode == "sign":
        source = np.sign(source)
    return (
        source.rolling(
            window=window,
            min_periods=window
        ).apply(
            func=lambda values: _shannon_entropy_entropy(
                values=values,
                bins=bins,
                normalize=normalize
            ),
            raw=True
        ),
    )


def shannon_entropy(
    prices: pd.Series,
    *,
    window: int = 64,
    bins: int = 10,
    normalize: bool = True,
    value_mode: str = "raw"
) -> pd.Series:
    """Trailing histogram entropy in nats, optionally divided by log(bins). Bins are determined within each window; raw/sign modes and missing windows stay explicit."""
    _aligned(prices)
    _shannon_entropy_validate_window(
        window=window,
        name="window"
    )
    _shannon_entropy_validate_window(
        window=bins,
        name="bins"
    )
    if bins <= 1:
        raise ValueError("bins must be greater than 1.")
    resolved_mode = str(value_mode).strip().lower()
    if resolved_mode not in {"raw", "sign"}:
        raise ValueError("value_mode must be one of ['raw', 'sign'].")
    result = _kernel_shannon_entropy(
        _input_source_col=prices,
        bins=bins,
        normalize=normalize,
        resolved_mode=resolved_mode,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="shannon_entropy"
    )


def _permutation_entropy_permutation_entropy(
    values: np.ndarray,
    *,
    order: int,
    delay: int,
    normalize: bool
) -> float:
    series = np.asarray(
        a=values,
        dtype=float
    )
    if not np.isfinite(series).all():
        return np.nan
    pattern_count = series.size - delay * (order - 1)
    if pattern_count <= 0:
        return np.nan
    counts: dict[tuple[int, ...], int] = {}
    offsets = delay * np.arange(order)
    for start in range(pattern_count):
        pattern = tuple(
            np.argsort(
                a=series[start + offsets],
                kind="stable"
            ).tolist()
        )
        counts[pattern] = counts.get(
            pattern,
            0
        ) + 1
    probabilities = np.asarray(
        a=list(counts.values()),
        dtype=float
    )
    probabilities /= probabilities.sum()
    entropy = float(-np.sum(a=probabilities * np.log(probabilities)))
    if normalize:
        entropy /= float(np.log(factorial(order)))
    return entropy


def _permutation_entropy_validate_positive_int(
    value: int,
    *,
    name: str
) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")


def _kernel_permutation_entropy(
    *,
    _input_source_col,
    delay,
    normalize,
    order,
    window
):
    source = _input_source_col.astype(dtype=float)
    return (
        source.rolling(
            window=window,
            min_periods=window
        ).apply(
            func=lambda values: _permutation_entropy_permutation_entropy(
                values=values,
                order=order,
                delay=delay,
                normalize=normalize
            ),
            raw=True
        ),
    )


def permutation_entropy(
    prices: pd.Series,
    *,
    window: int = 64,
    order: int = 3,
    delay: int = 1,
    normalize: bool = True
) -> pd.Series:
    """Trailing ordinal-pattern entropy in nats, optionally divided by log(order!). Stable ordering breaks equal-value ties by original position; delay counts observations."""
    _aligned(prices)
    _permutation_entropy_validate_positive_int(
        value=window,
        name="window"
    )
    _permutation_entropy_validate_positive_int(
        value=order,
        name="order"
    )
    _permutation_entropy_validate_positive_int(
        value=delay,
        name="delay"
    )
    if order < 2:
        raise ValueError("order must be at least 2.")
    min_required = delay * (order - 1) + 1
    if window < min_required:
        raise ValueError("window must be at least delay * (order - 1) + 1.")
    result = _kernel_permutation_entropy(
        _input_source_col=prices,
        delay=delay,
        normalize=normalize,
        order=order,
        window=window
    )
    return pd.Series(
        data=result[0],
        index=prices.index,
        name="permutation_entropy"
    )


def _sample_entropy_values(
    values: np.ndarray,
    *,
    tolerance_scale: float = 0.2
) -> float:
    if not np.isfinite(values).all() or len(values) < 8:
        return np.nan
    tolerance = float(tolerance_scale * np.std(a=values))
    if tolerance <= 0.0:
        return 0.0

    def count_matches(order: int) -> int:
        vectors = np.asarray(a=[values[idx : idx + order] for idx in range(len(values) - order + 1)])
        count = 0
        for idx in range(len(vectors) - 1):
            distance = np.max(
                a=np.abs(vectors[idx + 1 :] - vectors[idx]),
                axis=1
            )
            count += int(np.sum(a=distance <= tolerance))
        return count

    matches_m = count_matches(2)
    matches_m1 = count_matches(3)
    if matches_m <= 0 or matches_m1 <= 0:
        return np.nan
    return float(-np.log(matches_m1 / matches_m))


def sample_entropy(
    values: pd.Series,
    *,
    window: int = 48,
    tolerance_scale: float = 0.2
) -> pd.Series:
    """Return trailing sample entropy using the preserved order-2/order-3 counts.

    Tolerance is tolerance_scale times population std within each complete finite
    window (at least 8 observations). Count distinct template pairs whose maximum
    coordinate distance is <= tolerance; return -log(matches3/matches2) in nats.
    Zero tolerance from a constant window returns zero; missing matches return
    NaN. Template-count conventions are fixed, with no fitting or lookahead.
    """
    _aligned(values)
    window = positive_int(
        value=window,
        field="window"
    )
    if window < 8:
        raise ValueError("window must be >= 8.")
    tolerance_scale = positive_float(
        value=tolerance_scale,
        field="tolerance_scale"
    )
    result = rolling_values(
        series=values.astype(dtype=float),
        window=window,
        min_periods=window,
        statistic="apply",
        raw=True,
        function=lambda sample: _sample_entropy_values(
            values=sample,
            tolerance_scale=tolerance_scale
        )
    )
    return result.rename(index="sample_entropy")
