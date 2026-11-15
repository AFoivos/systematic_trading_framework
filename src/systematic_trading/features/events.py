"""Pure positional event ages, transition pulses and cumulative scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ._validation import _aligned, _validate_boolean_parameter, positive_float


def _bars_since_values(
    events: np.ndarray,
    *,
    include_current: bool
) -> np.ndarray:
    result = np.full(
        shape=len(events),
        fill_value=np.nan,
        dtype=float
    )
    previous: int | None = None
    for position, event in enumerate(iterable=events):
        if include_current and event:
            previous = position
        if previous is not None:
            result[position] = float(position - previous)
        if not include_current and event:
            previous = position
    return result


def bars_since_event(
    events: pd.Series,
    *,
    include_current: bool = True
) -> pd.Series:
    """Count rows since an event, with NaN before the first available event.

    Missing events mean False; other values use boolean conversion. Current events
    have age zero by default. include_current=False reports age from a strictly
    prior event, including on an event row. No elapsed-time frequency is inferred.
    """
    _aligned(events)
    _validate_boolean_parameter(value=include_current, name="include_current")
    mask = events.where(
        cond=events.notna(),
        other=False
    ).astype(dtype=bool).to_numpy(dtype=bool)
    return pd.Series(
        data=_bars_since_values(
            events=mask,
            include_current=include_current
        ),
        index=events.index,
        name="bars_since_event",
        dtype="float64"
    )


def event_pulses(state: pd.Series) -> pd.Series:
    """Return boolean false-to-true pulses, treating missing/initial prior state as False.

    The first row is a pulse when its current state is True. Values follow boolean
    conversion; the input index is retained without reading a future observation.
    """
    _aligned(state)
    current = state.where(
        cond=state.notna(),
        other=False
    ).astype(dtype=bool)
    return current & ~current.shift(
        periods=1,
        fill_value=False
    ).astype(dtype=bool)


def _run_length_values(signs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    up = np.zeros(
        shape=len(signs),
        dtype=float
    )
    down = np.zeros(
        shape=len(signs),
        dtype=float
    )
    up_count = 0
    down_count = 0
    for idx, value in enumerate(iterable=signs):
        if np.isfinite(value) and value > 0.0:
            up_count += 1
            down_count = 0
        elif np.isfinite(value) and value < 0.0:
            down_count += 1
            up_count = 0
        else:
            up_count = 0
            down_count = 0
        up[idx] = up_count
        down[idx] = down_count
    return up, down


def _cusum_values(
    values: np.ndarray,
    threshold: float
) -> tuple[np.ndarray, np.ndarray]:
    positive = np.full(
        shape=len(values),
        fill_value=np.nan,
        dtype=float
    )
    negative = np.full(
        shape=len(values),
        fill_value=np.nan,
        dtype=float
    )
    pos_state = 0.0
    neg_state = 0.0
    for idx, value in enumerate(iterable=values):
        if not np.isfinite(value):
            pos_state = 0.0
            neg_state = 0.0
            continue
        pos_state = max(
            0.0,
            pos_state + float(value)
        )
        neg_state = min(
            0.0,
            neg_state + float(value)
        )
        positive[idx] = np.tanh(pos_state / threshold)
        negative[idx] = -np.tanh(abs(neg_state) / threshold)
        if pos_state >= threshold:
            pos_state = 0.0
        if abs(neg_state) >= threshold:
            neg_state = 0.0
    return positive, negative


def signed_run_lengths(values: pd.Series) -> pd.DataFrame:
    """Return float64 positive/negative run counts on the unchanged index.

    Finite positive/negative values increment their own count and reset the other.
    Zero, NaN and infinities reset both to zero. Magnitudes do not affect counts;
    the caller supplies the intended observations, signs or returns explicitly.
    """
    _aligned(values)
    up, down = _run_length_values(signs=values.astype(dtype=float).to_numpy())
    return pd.DataFrame(
        data={"positive": up, "negative": down},
        index=values.index
    )


def cusum_scores(
    values: pd.Series,
    *,
    threshold: float = 5.0
) -> pd.DataFrame:
    """Return float64 positive/negative tanh-scaled CUSUM scores.

    Accumulate max(0, positive+value) and min(0, negative+value). Emit the scaled
    score before resetting a side that reaches threshold. Nonfinite rows emit
    NaN and reset both accumulators. Threshold is explicit, finite and positive;
    scores are numerical states, with no regime or trading decision attached.
    """
    _aligned(values)
    threshold = positive_float(
        value=threshold,
        field="threshold"
    )
    positive, negative = _cusum_values(
        values=values.astype(dtype=float).to_numpy(),
        threshold=threshold
    )
    return pd.DataFrame(
        data={"positive": positive, "negative": negative},
        index=values.index
    )
