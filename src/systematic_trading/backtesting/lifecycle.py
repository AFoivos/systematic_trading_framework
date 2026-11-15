"""One-trade lifecycle calculations on a supplied OHLC path."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import fsum
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ..features._validation import (
    _finite_real,
    finite_non_negative,
    non_negative_int,
    positive_float,
)
from .timing import ExecutionWindow, _execution_position


@dataclass(frozen=True)
class PartialExit:
    """Close a fraction of the original size after reaching a favorable R level."""

    trigger_r: float
    fraction: float
    execution_at: Literal["trigger", "close", "next_open"] = "trigger"


@dataclass(frozen=True)
class StopLock:
    """Tighten the stop to an entry-relative R level after a favorable move."""

    trigger_r: float
    lock_r: float


@dataclass(frozen=True)
class TrailingStop:
    """Trail the favorable extreme by a fixed distance in initial risk units."""

    activation_r: float
    distance_r: float


@dataclass(frozen=True)
class TradeExit:
    """One exit fill as a fraction of the original position."""

    position: int
    price: float
    fraction: float
    reason: str
    trigger_r: float | None = None
    rule_index: int | None = None


@dataclass(frozen=True)
class TradeLifecycle:
    """Immutable fills, stop diagnostics and entry data for one trade.

    The simulator provides the original entry position, fill price,
    direction and initial risk distance in price units for downstream
    accounting and targets.
    """

    exits: tuple[TradeExit, ...]
    bars_held: int
    effective_stop_price: float
    max_favorable_r: float
    max_adverse_r: float
    entry_position: int | None = None
    entry_price: float | None = None
    side: Literal["long", "short"] | None = None
    initial_risk_distance: float | None = None
    take_profit_price: float | None = None


@dataclass(frozen=True)
class _BarArrays:
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray


@dataclass
class _PathState:
    stop_price: float
    favorable_extreme: float
    stop_reason: str = "stop_loss"
    favorable_r: float = 0.0
    adverse_r: float = 0.0
    bars_held: int = 0


@dataclass
class _PartialState:
    rules: tuple[PartialExit, ...]
    levels: tuple[float, ...]
    fired: list[bool]
    pending: list[int] = field(default_factory=list)
    fills: list[TradeExit] = field(default_factory=list)


@dataclass(frozen=True)
class _PathResult:
    final_position: int
    final_price: float
    final_reason: str
    partials: tuple[TradeExit, ...]
    state: _PathState


def _directional_distance(
    price: float,
    reference: float,
    *,
    is_short: bool
) -> float:
    return reference - price if is_short else price - reference


def _favorable_price(
    reference: float,
    distance: float,
    *,
    is_short: bool
) -> float:
    return reference - distance if is_short else reference + distance


def _resolve_dual_touch(
    *,
    tie_break: str,
    bar_open: float,
    effective_stop_price: float,
    take_profit_price: float,
    stop_reason: str
) -> tuple[float, str]:
    from ..targets.barriers import _resolve_barrier_tie_values

    if tie_break in {"conservative", "stop_loss"}:
        return float(effective_stop_price), stop_reason
    if tie_break == "take_profit":
        return float(take_profit_price), "take_profit"
    if tie_break == "closest_to_open":
        resolved = _resolve_barrier_tie_values(
            bar_open=bar_open,
            upper=take_profit_price,
            lower=effective_stop_price,
            tie_break="closest_to_open",
            equal_distance="lower"
        )
        if resolved == 1:
            return float(take_profit_price), "take_profit"
        return float(effective_stop_price), stop_reason
    raise ValueError("tie_break must be one of: conservative, stop_loss, take_profit, closest_to_open.")


def _tighten_stop(
    state: _PathState,
    *,
    candidate: float,
    reason: str,
    is_short: bool
) -> None:
    improved = (
        candidate < state.stop_price if is_short else candidate > state.stop_price
    )
    equal_with_priority = candidate == state.stop_price and reason != "breakeven_stop"
    if improved or equal_with_priority:
        state.stop_price = float(candidate)
        state.stop_reason = reason


def _record_excursion(
    state: _PathState,
    *,
    favorable_price: float,
    adverse_price: float,
    entry: float,
    risk_distance: float,
    is_short: bool
) -> None:
    favorable = _directional_distance(
        price=favorable_price,
        reference=entry,
        is_short=is_short
    )
    adverse = _directional_distance(
        price=adverse_price,
        reference=entry,
        is_short=is_short
    )
    state.favorable_r = max(
        state.favorable_r,
        favorable / risk_distance
    )
    state.adverse_r = min(
        state.adverse_r,
        adverse / risk_distance
    )


def _update_stops(
    state: _PathState,
    *,
    favorable_price: float,
    entry: float,
    risk_distance: float,
    is_short: bool,
    locks: tuple[tuple[str, StopLock], ...],
    trailing: TrailingStop | None
) -> None:
    for reason, lock in locks:
        if state.favorable_r >= lock.trigger_r:
            candidate = _favorable_price(
                reference=entry,
                distance=lock.lock_r * risk_distance,
                is_short=is_short
            )
            _tighten_stop(
                state=state,
                candidate=candidate,
                reason=reason,
                is_short=is_short
            )

    if trailing is None:
        return
    state.favorable_extreme = (
        min(
            state.favorable_extreme,
            favorable_price
        )
        if is_short
        else max(
            state.favorable_extreme,
            favorable_price
        )
    )
    if state.favorable_r >= trailing.activation_r:
        trailing_price = _favorable_price(
            reference=state.favorable_extreme,
            distance=trailing.distance_r * risk_distance,
            is_short=not is_short
        )
        _tighten_stop(
            state=state,
            candidate=trailing_price,
            reason="r_trailing_stop",
            is_short=is_short
        )


def _partial_fill(
    position: int,
    *,
    price: float,
    rule: PartialExit,
    rule_index: int
) -> TradeExit:
    return TradeExit(
        position=position,
        price=price,
        fraction=rule.fraction,
        reason="partial_exit",
        trigger_r=rule.trigger_r,
        rule_index=rule_index
    )


def _process_partial_exits(
    *,
    position: int,
    stop_position: int,
    opening: float,
    close: float,
    favorable: float,
    target: float,
    target_hit: bool,
    is_short: bool,
    partials: _PartialState,
    at_open: bool = False
) -> None:
    close_fills: list[TradeExit] = []
    for index, (rule, level) in enumerate(
        iterable=zip(
            partials.rules,
            partials.levels
        )
    ):
        if partials.fired[index] or (at_open and rule.execution_at != "trigger"):
            continue
        reached = _directional_distance(
            price=favorable,
            reference=level,
            is_short=is_short
        )
        if reached < 0.0:
            continue

        if rule.execution_at == "trigger":
            beyond_target = target_hit and (
                level < target if is_short else level > target
            )
            if beyond_target:
                continue
            price = min(
                opening,
                level
            ) if is_short else max(
                opening,
                level
            )
        elif rule.execution_at == "next_open":
            next_position = _execution_position(
                decision_position=position,
                delay=1
            )
            if not target_hit and next_position < stop_position:
                partials.pending.append(index)
                partials.fired[index] = True
            continue
        elif not target_hit:
            price = close
        else:
            continue

        partials.fired[index] = True
        fill = _partial_fill(
            position=position,
            price=price,
            rule=rule,
            rule_index=index
        )
        if rule.execution_at == "close":
            close_fills.append(fill)
        else:
            partials.fills.append(fill)
    partials.fills.extend(close_fills)


def _scan_trade_lifecycle(
    bars: _BarArrays,
    *,
    start_position: int,
    stop_position: int,
    entry: float,
    initial_stop: float,
    target: float,
    is_short: bool,
    risk_distance: float,
    tie_break: str,
    partial_rules: tuple[PartialExit, ...] = (),
    locks: tuple[tuple[str, StopLock], ...] = (),
    trailing: TrailingStop | None = None,
    close_via_partials: bool = False
) -> _PathResult:
    from ..targets.barriers import _barrier_hits_values, _opening_barrier_values

    state = _PathState(
        stop_price=initial_stop,
        favorable_extreme=entry
    )
    levels = tuple(
        _favorable_price(
            reference=entry,
            distance=rule.trigger_r * risk_distance,
            is_short=is_short
        )
        for rule in partial_rules
    )
    if any(not np.isfinite(level) or level <= 0.0 for level in levels):
        raise ValueError("Partial exit trigger prices must be positive and finite.")
    partials = _PartialState(
        rules=partial_rules,
        levels=levels,
        fired=[False] * len(partial_rules)
    )

    def finish(
        position: int,
        price: float,
        reason: str
    ) -> _PathResult:
        return _PathResult(
            final_position=position,
            final_price=price,
            final_reason=reason,
            partials=tuple(partials.fills),
            state=state
        )

    for position in range(
        start_position,
        stop_position
    ):
        opening = float(bars.opens[position])
        if not np.isfinite(opening) or opening <= 0.0:
            raise ValueError(f"Invalid open at position {position}.")

        state.bars_held += 1
        upper, lower = (
            (state.stop_price, target) if is_short else (target, state.stop_price)
        )
        opening_hit = _opening_barrier_values(
            bar_open=opening,
            upper=upper,
            lower=lower,
            lower_first=not is_short
        )
        if opening_hit:
            hit_stop = opening_hit == (1 if is_short else -1)
            reason = state.stop_reason if hit_stop else "take_profit"
            return finish(
                position=position,
                price=opening,
                reason=reason
            )

        for index in partials.pending:
            partials.fills.append(
                _partial_fill(
                    position=position,
                    price=opening,
                    rule=partial_rules[index],
                    rule_index=index
                )
            )
        partials.pending.clear()
        _process_partial_exits(
            position=position,
            stop_position=stop_position,
            opening=opening,
            close=opening,
            favorable=opening,
            target=target,
            target_hit=False,
            is_short=is_short,
            partials=partials,
            at_open=True
        )
        if close_via_partials and len(partials.fills) == len(partial_rules):
            return finish(
                position=position,
                price=partials.fills[-1].price,
                reason="partial_exit_complete"
            )
        high = float(bars.highs[position])
        low = float(bars.lows[position])
        close = float(bars.closes[position])
        if not all(np.isfinite(value) and value > 0.0 for value in (high, low, close)):
            raise ValueError(f"Invalid bar at position {position}.")

        hit_upper, hit_lower = _barrier_hits_values(
            high=high,
            low=low,
            upper=upper,
            lower=lower
        )
        stop_hit, target_hit = (
            (hit_upper, hit_lower) if is_short else (hit_lower, hit_upper)
        )
        if stop_hit and target_hit:
            price, reason = _resolve_dual_touch(
                tie_break=tie_break,
                bar_open=opening,
                effective_stop_price=state.stop_price,
                take_profit_price=target,
                stop_reason=state.stop_reason
            )
            return finish(
                position=position,
                price=price,
                reason=reason
            )
        if stop_hit:
            return finish(
                position=position,
                price=state.stop_price,
                reason=state.stop_reason
            )

        favorable = low if is_short else high
        _process_partial_exits(
            position=position,
            stop_position=stop_position,
            opening=opening,
            close=close,
            favorable=favorable,
            target=target,
            target_hit=target_hit,
            is_short=is_short,
            partials=partials
        )
        if close_via_partials and len(partials.fills) == len(partial_rules):
            return finish(
                position=position,
                price=partials.fills[-1].price,
                reason="partial_exit_complete"
            )
        if target_hit:
            return finish(
                position=position,
                price=target,
                reason="take_profit"
            )

        _record_excursion(
            state=state,
            favorable_price=favorable,
            adverse_price=high if is_short else low,
            entry=entry,
            risk_distance=risk_distance,
            is_short=is_short
        )
        if position == stop_position - 1:
            break
        _update_stops(
            state=state,
            favorable_price=favorable,
            entry=entry,
            risk_distance=risk_distance,
            is_short=is_short,
            locks=locks,
            trailing=trailing
        )

    final = stop_position - 1
    return finish(
        position=final,
        price=float(bars.closes[final]),
        reason="max_holding_close"
    )


def _float_array(values: ArrayLike) -> np.ndarray:
    array = np.asarray(a=values)
    if array.ndim != 1 or np.iscomplexobj(array):
        raise ValueError("Each price input must be a one-dimensional real array.")
    return array.astype(
        dtype=float,
        copy=False
    )


def _validated_partials(rules: Sequence[PartialExit]) -> tuple[tuple[PartialExit, ...], bool]:
    validated = []
    for rule in rules:
        trigger = positive_float(
            value=rule.trigger_r,
            field="partial trigger_r"
        )
        fraction = positive_float(
            value=rule.fraction,
            field="partial fraction"
        )
        if rule.execution_at not in ("trigger", "close", "next_open"):
            raise ValueError("Partial execution_at must be 'trigger', 'close' or 'next_open'.")
        validated.append(
            PartialExit(
                trigger_r=trigger,
                fraction=fraction,
                execution_at=rule.execution_at
            )
        )
    total = fsum(rule.fraction for rule in validated)
    if total > 1.0:
        raise ValueError("Partial fractions must sum to at most 1.")
    ordered = tuple(
        sorted(
            validated,
            key=lambda rule: rule.trigger_r
        )
    )
    return ordered, total == 1.0


def _validated_locks(rules: Sequence[StopLock]) -> tuple[tuple[str, StopLock], ...]:
    validated = []
    for rule in rules:
        trigger = positive_float(
            value=rule.trigger_r,
            field="stop lock trigger_r"
        )
        lock = _finite_real(
            value=rule.lock_r,
            field="stop lock lock_r"
        )
        if lock > trigger:
            raise ValueError("stop lock lock_r must be <= trigger_r.")
        reason = "breakeven_stop" if lock == 0.0 else "profit_lock_stop"
        rule = StopLock(
            trigger_r=trigger,
            lock_r=lock
        )
        validated.append((reason, rule))
    return tuple(validated)


def simulate_trade_lifecycle(
    opens: ArrayLike,
    highs: ArrayLike,
    lows: ArrayLike,
    closes: ArrayLike,
    *,
    window: ExecutionWindow,
    side: Literal["long", "short"],
    entry_price: float,
    initial_stop_price: float,
    take_profit_price: float | None = None,
    stop_locks: Sequence[StopLock] = (),
    trailing_stop: TrailingStop | None = None,
    partial_exits: Sequence[PartialExit] = (),
    tie_break: Literal["stop_loss", "take_profit", "closest_to_open"] = "stop_loss"
) -> TradeLifecycle:
    """Apply explicit stop and exit rules to one already specified trade.

    Parameters
    ----------
    opens, highs, lows, closes : array-like
        Equal-length one-dimensional price paths in supplied bar order.
        Prices required for evaluated fills and bars must be finite and positive.
    window : ExecutionWindow
        Entry position and half-open interval of exposed bars.
    side : {"long", "short"}
        Trade direction.
    entry_price, initial_stop_price : float
        Supplied fill and adverse stop prices. Their absolute difference is 1R.
    take_profit_price : float, optional
        Full exit at a favorable price.
    stop_locks : sequence of StopLock
        Entry-relative stop changes activated after favorable R thresholds.
    trailing_stop : TrailingStop, optional
        Stop following the favorable extreme at a fixed distance in R.
    partial_exits : sequence of PartialExit
        Fractions of original size, totaling at most one. Rules are ordered
        by increasing trigger and execute at most once. Fills that exhaust
        the original size close the trade.
    tie_break : {"stop_loss", "take_profit", "closest_to_open"}
        Full exit rule when both levels touch. Equal distances favor the stop.

    Returns
    -------
    TradeLifecycle
        Exit fills in time order. Opening full exits precede pending partials.
        When neither level gaps, pending and reached trigger orders can
        fill at the open. A surviving bar can trigger new partials and tighten
        the stop for the next bar. A target-only bar can fill intrabar trigger
        partials up to the target.
        The remaining fraction closes at the horizon when no full level hits.
        Excursions use completed exposure bars before the full exit.
    """
    bars = _BarArrays(
        opens=_float_array(values=opens),
        highs=_float_array(values=highs),
        lows=_float_array(values=lows),
        closes=_float_array(values=closes)
    )
    count = len(bars.opens)
    if any(len(values) != count for values in (bars.highs, bars.lows, bars.closes)):
        raise ValueError("Price arrays must have equal lengths.")
    entry_position = non_negative_int(
        value=window.entry_position,
        field="entry_position"
    )
    start = non_negative_int(
        value=window.first_exposed_position,
        field="first_exposed_position"
    )
    stop = non_negative_int(
        value=window.stop_position,
        field="stop_position"
    )
    if start not in (entry_position, entry_position + 1) or not start < stop <= count:
        raise ValueError("window must specify a valid nonempty exposure interval.")

    if side not in ("long", "short"):
        raise ValueError("side must be 'long' or 'short'.")
    if tie_break not in ("stop_loss", "take_profit", "closest_to_open"):
        raise ValueError("Invalid full-exit tie_break.")
    is_short = side == "short"
    entry = positive_float(
        value=entry_price,
        field="entry_price"
    )
    initial_stop = positive_float(
        value=initial_stop_price,
        field="initial_stop_price"
    )
    risk = _directional_distance(
        price=entry,
        reference=initial_stop,
        is_short=is_short
    )
    if risk <= 0.0:
        raise ValueError("initial_stop_price must be adverse to entry.")
    target = -np.inf if is_short else np.inf
    if take_profit_price is not None:
        target = positive_float(
            value=take_profit_price,
            field="take_profit_price"
        )
        if target >= entry if is_short else target <= entry:
            raise ValueError("take_profit_price must be favorable to entry.")

    trailing = None
    if trailing_stop is not None:
        trailing = TrailingStop(
            activation_r=finite_non_negative(
                value=trailing_stop.activation_r,
                field="activation_r"
            ),
            distance_r=positive_float(
                value=trailing_stop.distance_r,
                field="distance_r"
            )
        )
    rules, close_via_partials = _validated_partials(rules=partial_exits)
    result = _scan_trade_lifecycle(
        bars=bars,
        start_position=start,
        stop_position=stop,
        entry=entry,
        initial_stop=initial_stop,
        target=target,
        is_short=is_short,
        risk_distance=risk,
        tie_break=tie_break,
        partial_rules=rules,
        locks=_validated_locks(rules=stop_locks),
        trailing=trailing,
        close_via_partials=close_via_partials
    )
    exits = result.partials
    if result.final_reason != "partial_exit_complete":
        remaining = 1.0 - fsum(fill.fraction for fill in exits)
        terminal = TradeExit(
            position=result.final_position,
            price=positive_float(
                value=result.final_price,
                field="exit price"
            ),
            fraction=remaining,
            reason=result.final_reason
        )
        exits = (*exits, terminal)
    stop_price = positive_float(
        value=result.state.stop_price,
        field="effective stop price"
    )
    favorable = result.state.favorable_r
    adverse = result.state.adverse_r
    if not np.isfinite(favorable) or not np.isfinite(adverse):
        raise ValueError("Excursions must be finite in the supplied risk units.")
    return TradeLifecycle(
        exits=exits,
        bars_held=result.state.bars_held,
        effective_stop_price=stop_price,
        max_favorable_r=favorable,
        max_adverse_r=adverse,
        entry_position=entry_position,
        entry_price=entry,
        side=side,
        initial_risk_distance=risk,
        take_profit_price=target if take_profit_price is not None else None
    )
