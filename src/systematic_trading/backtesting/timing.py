"""Execution positions and exposure windows on a supplied observation grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..features._validation import (
    _validate_boolean_parameter,
    non_negative_int,
    positive_int,
)

_BarPhase = Literal["open", "close"]


@dataclass(frozen=True)
class ExecutionWindow:
    """Positional fill and half-open interval of exposed bars."""

    entry_position: int
    first_exposed_position: int
    stop_position: int


def _execution_position(
    decision_position: int,
    *,
    delay: int
) -> int:
    return decision_position + delay


def _execution_window_values(
    position: int,
    *,
    delay: int,
    entry_at: _BarPhase,
    horizon: int
) -> tuple[int, int, int]:
    entry = _execution_position(
        decision_position=position,
        delay=delay
    )
    start = entry if entry_at == "open" else entry + 1
    return entry, start, start + horizon


def execution_window(
    decision_position: int,
    *,
    n_observations: int,
    decision_at: _BarPhase = "close",
    execution_at: _BarPhase = "open",
    delay: int = 1,
    holding_bars: int | None = None,
    allow_partial_horizon: bool = False
) -> ExecutionWindow | None:
    """Translate a decision into a fill row and subsequent exposure interval.

    Parameters
    ----------
    decision_position : int
        Zero-based position where the decision is available.
    n_observations : int
        Row count of the supplied grid, in caller-defined order.
    decision_at, execution_at : {"open", "close"}
        Phase of availability and execution. A close decision cannot
        execute at the open of the same bar.
    delay : int, default=1
        Nonnegative row offset from decision to execution.
    holding_bars : int, optional
        Positive count of exposed bars. Omit to use the observed tail.
    allow_partial_horizon : bool, default=False
        Allow a truncated tail when fewer than holding_bars remain.

    Returns
    -------
    ExecutionWindow or None
        A fill at the open is exposed during the fill bar. A fill at the
        close starts exposure on the following bar. Stop is exclusive.
        An unavailable fill or exposure interval returns None.
    """
    count = non_negative_int(
        value=n_observations,
        field="n_observations"
    )
    position = non_negative_int(
        value=decision_position,
        field="decision_position"
    )
    delay = non_negative_int(
        value=delay,
        field="delay"
    )
    partial = _validate_boolean_parameter(value=allow_partial_horizon, name="allow_partial_horizon")
    if position >= count:
        raise ValueError("decision_position must refer to a supplied observation.")
    if decision_at not in ("open", "close") or execution_at not in ("open", "close"):
        raise ValueError("decision_at and execution_at must be 'open' or 'close'.")
    if delay == 0 and decision_at == "close" and execution_at == "open":
        raise ValueError("execution cannot precede the decision.")
    horizon = (
        0
        if holding_bars is None
        else positive_int(
            value=holding_bars,
            field="holding_bars"
        )
    )

    entry, start, stop = _execution_window_values(
        position=position,
        delay=delay,
        entry_at=execution_at,
        horizon=horizon
    )
    if entry >= count or start >= count:
        return None
    if holding_bars is None:
        stop = count
    elif stop > count:
        if not partial:
            return None
        stop = count
    return ExecutionWindow(
        entry_position=entry,
        first_exposed_position=start,
        stop_position=stop
    )
