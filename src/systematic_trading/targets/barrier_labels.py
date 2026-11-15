"""Aligned triple-barrier labels and excursions from supplied price paths."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
import pandas as pd

from ._common import _choice, _positive_horizon, _target_inputs
from .barriers import (
    BarrierTouch,
    _barrier_levels,
    _barrier_window,
    _double_touch_values,
    _first_barrier_touch_values,
)

_POSITION_COLUMNS = (
    "entry_position",
    "exit_position",
    "label_position",
    "bars_observed",
    "intrabar_position",
)
_VALUE_COLUMNS = (
    "entry_price",
    "upper_barrier",
    "lower_barrier",
    "risk_distance",
    "exit_price",
    "label",
    "side_label",
    "gross_return",
    "gross_r",
    "mfe_r",
    "mae_r",
)


def _parameter(
    values,
    index,
    name
):
    if isinstance(values, pd.Series):
        if not index.equals(other=values.index):
            raise ValueError(f"{name} must have identical index and order to the path.")
        return values.to_numpy(
            dtype=float,
            na_value=np.nan,
            copy=True
        )
    if (
        isinstance(values, Real)
        and not isinstance(values, (bool, np.bool_))
        and np.isfinite(values)
    ):
        return np.full(
            shape=len(index),
            fill_value=values,
            dtype=float
        )
    raise ValueError(f"{name} must be a finite real scalar or aligned Series.")


def _path_extrema_values(
    high,
    low,
    *,
    start,
    stop
):
    """Return observed extrema on a supplied interval, preserving legacy NaN rules."""
    high, low = high[start:stop], low[start:stop]
    return (
        float(np.nanmax(a=high)) if np.isfinite(high).any() else np.nan,
        float(np.nanmin(a=low)) if np.isfinite(low).any() else np.nan,
    )


def _side_price_move(
    entry,
    price,
    side
):
    return (price - entry) * side


def _path_r_values(
    highs,
    lows,
    *,
    entry,
    exit_price,
    side,
    risk,
    start,
    stop,
    intrabar=None,
    child_start=None,
    child_stop=None,
    exit_open=None
):
    high, low = _path_extrema_values(
        high=highs,
        low=lows,
        start=start,
        stop=stop
    )
    observed_highs = [entry, exit_price, high]
    observed_lows = [entry, exit_price, low]
    if exit_open is not None:
        observed_highs.append(exit_open)
        observed_lows.append(exit_open)
    if child_start is not None:
        high, low = _path_extrema_values(
            high=intrabar[0],
            low=intrabar[1],
            start=child_start,
            stop=child_stop
        )
        observed_highs.append(high)
        observed_lows.append(low)
    high, low = np.nanmax(a=observed_highs), np.nanmin(a=observed_lows)
    favorable, adverse = (high, low) if side == 1 else (low, high)
    return (
        _side_price_move(
            entry=entry,
            price=favorable,
            side=side
        ) / risk,
        _side_price_move(
            entry=entry,
            price=adverse,
            side=side
        ) / risk,
    )


def _intrabar_arrays(
    parent,
    high,
    low,
    opens,
    size,
    *,
    need_open
):
    if all(value is None for value in (parent, high, low, opens)):
        return None
    if (
        not isinstance(parent, pd.Series)
        or not pd.api.types.is_integer_dtype(parent.dtype)
        or parent.isna().any()
    ):
        raise ValueError("intrabar_parent must be an integer Series of parent positions.")
    if high is None or low is None or (need_open and opens is None):
        raise ValueError("Supply intrabar_high and intrabar_low, and intrabar_open with open priority.")
    series = _target_inputs(
        high,
        low,
        *((opens,) if opens is not None else ())
    )
    if not parent.index.equals(other=high.index):
        raise ValueError("Intrabar inputs must have identical index and order.")
    positions = parent.to_numpy(
        dtype=np.int64,
        copy=True
    )
    if ((positions < 0) | (positions >= size)).any() or (
        positions[1:] < positions[:-1]
    ).any():
        raise ValueError("Intrabar parent positions must be nondecreasing and within the supplied path.")
    path = [s.to_numpy(
        dtype=float,
        copy=False
    ) for s in series]
    return path[0], path[1], path[2] if opens is not None else None, positions


def _resolve_path_tie(
    touch,
    *,
    upper,
    lower,
    opens,
    tie,
    equal,
    intrabar,
    open_priority,
    missing
):
    """Refine the first double touch without scanning the parent path again."""
    position = touch.position
    high, low, child_opens, parents = intrabar
    start, stop = (
        int(
            parents.searchsorted(
                position,
                side=side
            )
        ) for side in ("left", "right")
    )
    if start < stop:
        child = _first_barrier_touch_values(
            high=high,
            low=low,
            opens=child_opens,
            upper=upper,
            lower=lower,
            start=start,
            stop=stop,
            tie_break="ambiguous",
            equal_distance="ambiguous",
            open_priority=open_priority,
            missing=missing
        )
        if child.kind in {"upper", "lower"}:
            return (
                BarrierTouch(
                    kind=child.kind,
                    position=position,
                    price=child.price,
                    ambiguous=True,
                    at_open=child.at_open
                ),
                start,
                child.position,
            )
        if child.kind == "unavailable":
            return (
                BarrierTouch(
                    kind="unavailable",
                    position=position,
                    price=None,
                    ambiguous=True
                ),
                None,
                None,
            )
    opening = None if opens is None else float(opens[position])
    return (
        _double_touch_values(
            bar_open=opening,
            upper=upper,
            lower=lower,
            position=position,
            tie_break=tie,
            equal_distance=equal,
            missing=missing
        ),
        None,
        None,
    )


def triple_barrier_outcomes(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    *,
    upper_distance,
    lower_distance,
    horizon: int,
    entry_at: str,
    entry_delay: int,
    tie_break: str,
    open: pd.Series | None = None,
    side=1,
    distance_unit: str = "price",
    equal_distance: str = "ambiguous",
    open_priority: bool = False,
    missing: str = "stop",
    intrabar_parent: pd.Series | None = None,
    intrabar_high: pd.Series | None = None,
    intrabar_low: pd.Series | None = None,
    intrabar_open: pd.Series | None = None
) -> pd.DataFrame:
    """Return fixed triple-barrier labels, timing and gross path statistics at t.

    Row t uses side and distances supplied at t. Entry is at open or close of
    t + entry_delay; open requires delay >= 1 for decisions at close of t.
    The horizon counts scanned bars, starting at the entry bar for open entry
    and the following bar for close entry. A full horizon is required at the
    dataset boundary, even for a possible early touch. Terminal exit uses the
    last scanned close only if no bound was touched. Position columns are
    zero-based iloc on the original grid; no sorting, filling or row dropping.

    Distances are strictly positive price distances or fractions of the entry
    price, supplied as scalars or Series with matching index and order. Side
    +1/-1 selects long/short; 0 or missing skips a decision. Side sets the
    profit/stop mapping and the initial risk distance, not the price bounds.
    Tie rules are upper/lower/profit/stop/closest_to_open/ambiguous. The equal
    distance convention accepts upper/lower/profit/stop/ambiguous. Open
    priority, when selected, reports a crossing open rather than the barrier.

    Optional intrabar series share an index with intrabar_parent, an integer
    Series mapping each supplied child bar to a nondecreasing parent iloc.
    Supply ordered, complete subpaths. Only the first simultaneous parent
    touch is refined. A first child touch supplies the numerical exit; without
    resolving child evidence the caller's tie rule applies. Child ambiguity
    does not cause a search past that child. Child opens are needed with open
    priority. Label availability remains at the end of the resolving parent.

    label is +1 upper, -1 lower or 0 timeout. side_label is +1 profit,
    -1 stop or 0 timeout. gross_return is side * (exit/entry - 1); gross_r
    is the oriented price change divided by the initial stop distance. No
    fees, slippage, trade sizing or guaranteed fills are implied. Excursions
    in R use completed bars before exit, plus entry and exit prices, and a
    known opening price if available before the touch. They exclude unknown
    exit-bar extrema after a touch; on child resolution they use completed
    child bars and the child touch. Timeout includes the full terminal bar.
    Missing required observations either stop the event or raise. Missing
    parameters, unresolved ties and unavailable horizons stay unlabeled.
    Use label_position to purge overlapping training labels; these outcomes
    use future prices and belong outside causal model inputs.
    """
    horizon = _positive_horizon(horizon=horizon)
    entry_at = _choice(
        value=entry_at,
        name="entry_at",
        choices={"open", "close"}
    )
    if (
        isinstance(entry_delay, (bool, np.bool_))
        or not isinstance(entry_delay, Integral)
        or entry_delay < (1 if entry_at == "open" else 0)
    ):
        raise ValueError("entry_delay must be an integer >= 1 for open entry and >= 0 for close entry.")
    entry_delay = int(entry_delay)
    tie = _choice(
        value=tie_break,
        name="tie_break",
        choices={"upper", "lower", "profit", "stop", "closest_to_open", "ambiguous"}
    )
    equal = _choice(
        value=equal_distance,
        name="equal_distance",
        choices={"upper", "lower", "profit", "stop", "ambiguous"}
    )
    unit = _choice(
        value=distance_unit,
        name="distance_unit",
        choices={"price", "fraction"}
    )
    missing = _choice(
        value=missing,
        name="missing",
        choices={"raise", "stop"}
    )
    if not isinstance(open_priority, (bool, np.bool_)):
        raise ValueError("open_priority must be boolean.")
    if open is None and (
        entry_at == "open" or open_priority or tie == "closest_to_open"
    ):
        raise ValueError("open is required for open entry, open priority or closest_to_open.")
    path = _target_inputs(
        high,
        low,
        close,
        *((open,) if open is not None else ())
    )
    highs, lows, closes = (
        value.to_numpy(
            dtype=float,
            copy=False
        ) for value in path[:3]
    )
    opens = None if open is None else path[3].to_numpy(
        dtype=float,
        copy=False
    )
    n, index = len(close), close.index
    up = _parameter(
        values=upper_distance,
        index=index,
        name="upper_distance"
    )
    down = _parameter(
        values=lower_distance,
        index=index,
        name="lower_distance"
    )
    direction = _parameter(
        values=side,
        index=index,
        name="side"
    )
    if (
        np.isinf(direction).any()
        or not np.isin(direction[~np.isnan(direction)], [-1, 0, 1]).all()
    ):
        raise ValueError("side must contain only -1, 0, 1 or NaN.")
    for name, given, values in (
        ("upper_distance", upper_distance, up),
        ("lower_distance", lower_distance, down),
    ):
        if (
            (not isinstance(given, pd.Series) and given <= 0)
            or np.isinf(values).any()
            or (values <= 0).any()
        ):
            raise ValueError(f"{name} must be positive or NaN.")
    intrabar = _intrabar_arrays(
        parent=intrabar_parent,
        high=intrabar_high,
        low=intrabar_low,
        opens=intrabar_open,
        size=n,
        need_open=open_priority
    )
    positions = {name: np.full(
        shape=n,
        fill_value=-1,
        dtype=np.int64
    ) for name in _POSITION_COLUMNS}
    values = {name: np.full(
        shape=n,
        fill_value=np.nan
    ) for name in _VALUE_COLUMNS}
    kind = np.full(
        shape=n,
        fill_value="unavailable_horizon",
        dtype=object
    )
    ambiguous, at_open = np.zeros(
        shape=n,
        dtype=bool
    ), np.zeros(
        shape=n,
        dtype=bool
    )
    side_mapping = {
        1: {"profit": "upper", "stop": "lower"},
        -1: {"profit": "lower", "stop": "upper"},
    }

    for t in range(n):
        side_value = direction[t]
        if np.isnan(side_value) or side_value == 0:
            kind[t] = "no_event"
            continue
        if np.isnan(up[t]) or np.isnan(down[t]):
            kind[t] = "unavailable_distance"
            continue
        entry_pos, start, stop = _barrier_window(
            position=t,
            delay=entry_delay,
            entry_at=entry_at,
            horizon=horizon
        )
        if stop > n:
            continue
        entry_price = float(opens[entry_pos] if entry_at == "open" else closes[entry_pos])
        if not np.isfinite(entry_price) or entry_price <= 0.0:
            if missing == "raise":
                raise ValueError(f"Entry price must be finite and positive at position {entry_pos}.")
            kind[t] = "unavailable_entry"
            continue
        upper, lower = _barrier_levels(
            entry=entry_price,
            upper_distance=float(up[t]),
            lower_distance=float(down[t]),
            unit=unit
        )
        risk = float(down[t] if side_value == 1 else up[t])
        if unit == "fraction":
            risk *= entry_price
        if not (
            np.isfinite(upper)
            and np.isfinite(lower)
            and np.isfinite(risk)
            and lower < entry_price < upper
            and risk > 0
        ):
            raise ValueError(f"Distances must yield finite barriers around entry at position {t}.")
        (
            values["entry_price"][t],
            values["upper_barrier"][t],
            values["lower_barrier"][t],
        ) = (entry_price, upper, lower)
        values["risk_distance"][t] = risk
        positions["entry_position"][t] = entry_pos
        mapping = side_mapping[side_value]
        price_tie, price_equal = mapping.get(
            tie,
            tie
        ), mapping.get(
            equal,
            equal
        )
        touch = _first_barrier_touch_values(
            high=highs,
            low=lows,
            opens=opens,
            upper=upper,
            lower=lower,
            start=start,
            stop=stop,
            tie_break=price_tie if intrabar is None else "ambiguous",
            equal_distance=price_equal,
            open_priority=open_priority,
            missing=missing
        )
        child_start, child_position = None, None
        if touch.kind == "ambiguous" and intrabar is not None:
            touch, child_start, child_position = _resolve_path_tie(
                touch=touch,
                upper=upper,
                lower=lower,
                opens=opens,
                tie=price_tie,
                equal=price_equal,
                intrabar=intrabar,
                open_priority=open_priority,
                missing=missing
            )
        ambiguous[t], at_open[t] = touch.ambiguous, touch.at_open
        kind[t] = touch.kind
        if touch.kind in {"unavailable", "ambiguous"}:
            continue
        if touch.kind == "none":
            exit_pos, exit_price, label = stop - 1, float(closes[stop - 1]), 0
            if not np.isfinite(exit_price):
                if missing == "raise":
                    raise ValueError(f"Unavailable terminal close at position {exit_pos}.")
                kind[t] = "unavailable"
                continue
            kind[t] = "timeout"
            extrema_stop = stop
        else:
            exit_pos, exit_price = touch.position, touch.price
            label = 1 if touch.kind == "upper" else -1
            extrema_stop = exit_pos
        positions["exit_position"][t] = positions["label_position"][t] = exit_pos
        positions["bars_observed"][t] = exit_pos - start + 1
        if child_position is not None:
            positions["intrabar_position"][t] = child_position
        values["exit_price"][t], values["label"][t], values["side_label"][t] = (
            exit_price,
            label,
            side_value * label,
        )
        values["gross_return"][t] = side_value * (exit_price / entry_price - 1.0)
        values["gross_r"][t] = (
            _side_price_move(
                entry=entry_price,
                price=exit_price,
                side=side_value
            ) / risk
        )
        exit_open = None
        if label and not touch.at_open:
            if child_position is not None and intrabar[2] is not None:
                opening = intrabar[2][child_position]
            elif child_position is None and opens is not None:
                opening = opens[exit_pos]
            else:
                opening = np.nan
            if np.isfinite(opening):
                exit_open = opening
        values["mfe_r"][t], values["mae_r"][t] = _path_r_values(
            highs=highs,
            lows=lows,
            entry=entry_price,
            exit_price=exit_price,
            side=side_value,
            risk=risk,
            start=start,
            stop=extrema_stop,
            intrabar=intrabar,
            child_start=child_start,
            child_stop=child_position,
            exit_open=exit_open
        )
    data = {
        name: pd.arrays.IntegerArray(
            arr,
            arr == -1
        ) for name, arr in positions.items()
    }
    return pd.DataFrame(
        data={**data, **values, "kind": kind, "ambiguous": ambiguous, "at_open": at_open},
        index=index.copy(deep=True)
    )


__all__ = ["triple_barrier_outcomes"]
