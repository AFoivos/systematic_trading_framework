"""Numerical first-touch primitives on explicitly supplied bounded price paths."""

from __future__ import annotations

from ..backtesting.timing import _execution_window_values as _barrier_window

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd

from ._common import _finite_number, _target_inputs


@dataclass(frozen=True)
class BarrierTouch:
    """Immutable first event: kind, absolute iloc position and numerical touch price.

    kind is upper, lower, ambiguous, unavailable or none. position/price are None
    when no event exists; ambiguous/unavailable events retain a position but no
    price. ambiguous records a simultaneous high/low touch even when a supplied
    convention resolves it. at_open distinguishes an observed opening crossing.
    price is the supplied bound or crossing open, not a guaranteed executable fill.
    """

    kind: str
    position: int | None
    price: float | None
    ambiguous: bool = False
    at_open: bool = False


def _barrier_hits_values(
    high,
    low,
    upper,
    lower,
    *,
    finite_only=False
):
    """Own inclusive range comparisons; raw profiles preserve historical Inf rules."""
    return (
        bool((not finite_only or np.isfinite(high)) and high >= upper),
        bool((not finite_only or np.isfinite(low)) and low <= lower),
    )


def _opening_barrier_values(
    bar_open,
    upper,
    lower,
    *,
    finite_only=False,
    lower_first=False
):
    if bar_open is None or (finite_only and not np.isfinite(bar_open)):
        return 0
    if lower_first and bar_open <= lower:
        return -1
    if bar_open >= upper:
        return 1
    if not lower_first and bar_open <= lower:
        return -1
    return 0


def _scaled_barrier_distances(
    scale: float,
    stop_multiple: float,
    target_multiple: float,
    *,
    minimum_distance: float | None
) -> tuple[float, float]:
    stop_distance = scale * stop_multiple
    target_distance = scale * target_multiple
    if minimum_distance is None:
        return stop_distance, target_distance
    return max(
        stop_distance,
        minimum_distance
    ), max(
        target_distance,
        minimum_distance
    )


def _barrier_levels(
    entry,
    upper_distance,
    lower_distance,
    *,
    unit="price",
    lower_factor_floor=None
):
    if unit == "price":
        return entry + upper_distance, entry - lower_distance
    lower_factor = 1.0 - lower_distance
    if lower_factor_floor is not None:
        lower_factor = max(
            lower_factor,
            lower_factor_floor
        )
    return entry * (1.0 + upper_distance), entry * lower_factor


def _resolve_barrier_tie_values(
    bar_open,
    upper,
    lower,
    *,
    tie_break,
    equal_distance
):
    """Own tie arithmetic; private midpoint preserves the old price-label fallback."""
    if tie_break == "upper":
        return 1
    if tie_break == "lower":
        return -1
    if tie_break == "ambiguous":
        return 0
    upper_distance = abs(bar_open - upper)
    lower_distance = abs(bar_open - lower)
    if upper_distance < lower_distance:
        return 1
    if lower_distance < upper_distance:
        return -1
    if equal_distance == "midpoint":
        return 1 if bar_open >= (upper + lower) / 2.0 else -1
    return {"upper": 1, "lower": -1, "ambiguous": 0}[equal_distance]


def _unavailable_touch(
    position,
    missing
):
    if missing == "raise":
        raise ValueError(f"Unavailable observation in barrier path at position {position}.")
    return BarrierTouch(
        kind="unavailable",
        position=position,
        price=None
    )


def _double_touch_values(
    bar_open,
    upper,
    lower,
    position,
    *,
    tie_break,
    equal_distance,
    missing
):
    if (
        missing is not None
        and tie_break == "closest_to_open"
        and (bar_open is None or not np.isfinite(bar_open))
    ):
        return _unavailable_touch(
            position=position,
            missing=missing
        )
    chosen = _resolve_barrier_tie_values(
        bar_open=bar_open,
        upper=upper,
        lower=lower,
        tie_break=tie_break,
        equal_distance=equal_distance
    )
    if chosen == 0:
        return BarrierTouch(
            kind="ambiguous",
            position=position,
            price=None,
            ambiguous=True
        )
    return BarrierTouch(
        kind="upper" if chosen == 1 else "lower",
        position=position,
        price=float(upper if chosen == 1 else lower),
        ambiguous=True
    )


def _first_barrier_touch_values(
    high,
    low,
    opens,
    *,
    upper,
    lower,
    start,
    stop,
    tie_break,
    equal_distance,
    open_priority=False,
    finite_only=False,
    finite_open=False,
    missing=None
):
    """Own chronological search; consumers provide their exact interval and profiles."""
    for position in range(
        start,
        stop
    ):
        bar_open = None if opens is None else float(opens[position])
        if open_priority:
            if missing is not None and (bar_open is None or not np.isfinite(bar_open)):
                return _unavailable_touch(
                    position=position,
                    missing=missing
                )
            opening = _opening_barrier_values(
                bar_open=bar_open,
                upper=upper,
                lower=lower,
                finite_only=finite_open
            )
            if opening:
                return BarrierTouch(
                    kind="upper" if opening == 1 else "lower",
                    position=position,
                    price=bar_open,
                    at_open=True
                )
        bar_high, bar_low = float(high[position]), float(low[position])
        if missing is not None and not np.isfinite([bar_high, bar_low]).all():
            return _unavailable_touch(
                position=position,
                missing=missing
            )
        hit_upper, hit_lower = _barrier_hits_values(
            high=bar_high,
            low=bar_low,
            upper=upper,
            lower=lower,
            finite_only=finite_only
        )
        if not hit_upper and not hit_lower:
            continue
        if hit_upper and hit_lower:
            return _double_touch_values(
                bar_open=bar_open,
                upper=upper,
                lower=lower,
                position=position,
                tie_break=tie_break,
                equal_distance=equal_distance,
                missing=missing
            )
        return BarrierTouch(
            kind="upper" if hit_upper else "lower",
            position=position,
            price=float(upper if hit_upper else lower)
        )
    return BarrierTouch(
        kind="none",
        position=None,
        price=None
    )


def _bounds(
    upper,
    lower,
    tie_break,
    equal_distance
):
    upper, lower = _finite_number(
        value=upper,
        name="upper"
    ), _finite_number(
        value=lower,
        name="lower"
    )
    if upper <= lower:
        raise ValueError("upper must be greater than lower.")
    if tie_break not in {"upper", "lower", "ambiguous", "closest_to_open"}:
        raise ValueError("tie_break must be upper, lower, ambiguous or closest_to_open.")
    if equal_distance not in {"upper", "lower", "ambiguous"}:
        raise ValueError("equal_distance must be upper, lower or ambiguous.")
    return upper, lower


def resolve_barrier_tie(
    *,
    upper,
    lower,
    tie_break,
    open=None,
    equal_distance="ambiguous"
) -> str:
    """Resolve a known double touch using an explicitly supplied convention.

    No convention is inferred from high/low data. closest_to_open requires a finite
    open; equal distances stay ambiguous unless explicitly resolved. Bounds are
    finite and ordered, in arbitrary consistent price units. This is numerical
    tie handling, not observed intrabar ordering or a trading policy preset.
    """
    upper, lower = _bounds(
        upper=upper,
        lower=lower,
        tie_break=tie_break,
        equal_distance=equal_distance
    )
    if tie_break == "closest_to_open":
        if open is None:
            raise ValueError("closest_to_open requires open.")
        open = _finite_number(
            value=open,
            name="open"
        )
    chosen = _resolve_barrier_tie_values(
        bar_open=open,
        upper=upper,
        lower=lower,
        tie_break=tie_break,
        equal_distance=equal_distance
    )
    return {1: "upper", -1: "lower", 0: "ambiguous"}[chosen]


def first_barrier_touch(
    high: pd.Series,
    low: pd.Series,
    *,
    upper,
    lower,
    tie_break,
    open: pd.Series | None = None,
    start=0,
    stop=None,
    equal_distance="ambiguous",
    open_priority=False,
    missing="raise"
) -> BarrierTouch:
    """Scan [start, stop) by position for the first inclusive fixed-bound touch.

    Inputs share exact index/order; duplicate/unsorted/non-time indices are kept.
    stop defaults to supplied path length, never clipped or inferred from a signal.
    The caller selects which bars are available after entry. start/stop are absolute
    iloc positions, with 0 <= start <= stop <= len(path). No entry delay, horizon,
    volatility, target/stop direction, terminal-close outcome or costs are inferred.

    tie_break is required: upper, lower, ambiguous or closest_to_open. Equal-distance
    fallback defaults to ambiguous. Supplied open is required for closest_to_open
    or open_priority=True. Priority explicitly evaluates opening crossings before
    high/low touches, and reports that observed open as price. A crossing open is
    sufficient evidence even if its later high/low is unavailable.

    Nonfinite required observations raise by default; missing='stop' returns an
    unavailable event at that row, without silently skipping unknown path history.
    Data after the first event is not scanned. No automatic OHLC schema, sorting,
    filling, I/O, state mutation or hidden randomness. This is a future-path outcome
    when applied to bars after t; keep it outside causal model inputs. All supplied
    boundaries and any scale estimates must respect their availability at entry.
    """
    series = _target_inputs(
        high,
        low,
        *((open,) if open is not None else ())
    )
    upper, lower = _bounds(
        upper=upper,
        lower=lower,
        tie_break=tie_break,
        equal_distance=equal_distance
    )
    if not isinstance(open_priority, (bool, np.bool_)):
        raise ValueError("open_priority must be boolean.")
    if (open_priority or tie_break == "closest_to_open") and open is None:
        raise ValueError("open is required for opening priority or closest_to_open.")
    if missing not in {"raise", "stop"}:
        raise ValueError("missing must be raise or stop.")
    stop = len(high) if stop is None else stop
    if any(
        isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral)
        for x in (start, stop)
    ):
        raise ValueError("start and stop must be integral positions.")
    if not 0 <= start <= stop <= len(high):
        raise ValueError("Require 0 <= start <= stop <= path length.")
    arrays = [s.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True
    ) for s in series]
    return _first_barrier_touch_values(
        high=arrays[0],
        low=arrays[1],
        opens=arrays[2] if open is not None else None,
        upper=upper,
        lower=lower,
        start=int(start),
        stop=int(stop),
        tie_break=tie_break,
        equal_distance=equal_distance,
        open_priority=bool(open_priority),
        finite_only=True,
        finite_open=True,
        missing=missing
    )


__all__ = ["BarrierTouch", "first_barrier_touch", "resolve_barrier_tie"]
