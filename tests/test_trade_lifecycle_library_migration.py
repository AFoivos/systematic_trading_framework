from __future__ import annotations

import numpy as np
import pytest

from systematic_trading.backtesting import (
    ExecutionWindow,
    PartialExit,
    StopLock,
    TradeExit,
    TrailingStop,
    execution_window,
    simulate_trade_lifecycle,
)

_FULL_WINDOW = ExecutionWindow(
    entry_position=0,
    first_exposed_position=0,
    stop_position=3
)


def test_long_trailing_stop_starts_next_bar_and_gap_fills_at_open() -> None:
    opens = np.array([100.0, 105.0, np.nan])
    highs = np.array([112.0, np.nan, np.nan])
    lows = np.array([96.0, np.nan, np.nan])
    closes = np.array([105.0, np.nan, np.nan])
    originals = [values.copy() for values in (opens, highs, lows, closes)]
    trail = TrailingStop(
        activation_r=1.0,
        distance_r=0.5
    )
    partial = PartialExit(
        trigger_r=1.0,
        fraction=0.25
    )
    lifecycle = simulate_trade_lifecycle(
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        window=_FULL_WINDOW,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        trailing_stop=trail,
        partial_exits=(partial,)
    )

    assert lifecycle.bars_held == 2
    assert lifecycle.effective_stop_price == 109.5
    assert lifecycle.max_favorable_r == 2.4
    assert lifecycle.max_adverse_r == -0.8
    assert lifecycle.exits == (
        TradeExit(position=0, price=105.0, fraction=0.25, reason="partial_exit", trigger_r=1.0, rule_index=0),
        TradeExit(position=1, price=105.0, fraction=0.75, reason="r_trailing_stop"),
    )
    for actual, original in zip((opens, highs, lows, closes), originals):
        np.testing.assert_array_equal(x=actual, y=original)


def test_short_trailing_stop_uses_the_same_adverse_first_timing() -> None:
    trail = TrailingStop(
        activation_r=1.0,
        distance_r=0.5
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 95.0, 96.0],
        highs=[104.0, 98.0, 99.0],
        lows=[88.0, 89.0, 95.0],
        closes=[95.0, 96.0, 96.0],
        window=_FULL_WINDOW,
        side="short",
        entry_price=100.0,
        initial_stop_price=105.0,
        trailing_stop=trail
    )

    assert lifecycle.effective_stop_price == 90.5
    assert lifecycle.exits[0].position == 1
    assert lifecycle.exits[0].price == 95.0
    assert lifecycle.exits[0].reason == "r_trailing_stop"


@pytest.mark.parametrize(
    argnames=("second_open", "expected_positions", "expected_prices", "expected_fractions"),
    argvalues=[
        (104.0, [1, 1], [104.0, 95.0], [0.25, 0.75]),
        (94.0, [1], [94.0], [1.0]),
    ]
)
def test_pending_partial_is_filled_at_open_or_cancelled_by_opening_stop(
    second_open: float,
    expected_positions: list[int],
    expected_prices: list[float],
    expected_fractions: list[float]
) -> None:
    rule = PartialExit(
        trigger_r=1.0,
        fraction=0.25,
        execution_at="next_open"
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, second_open, 102.0],
        highs=[106.0, 106.0, 104.0],
        lows=[98.0, 94.0, 97.0],
        closes=[105.0, 96.0, 99.0],
        window=_FULL_WINDOW,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        partial_exits=(rule,)
    )

    assert [fill.position for fill in lifecycle.exits] == expected_positions
    assert [fill.price for fill in lifecycle.exits] == expected_prices
    assert [fill.fraction for fill in lifecycle.exits] == expected_fractions
    assert lifecycle.exits[-1].reason == "stop_loss"


def test_open_trigger_precedes_intrabar_stop_at_an_established_position() -> None:
    window = execution_window(
        decision_position=0,
        n_observations=3,
        execution_at="close",
        delay=0
    )
    assert window is not None
    partial = PartialExit(
        trigger_r=1.0,
        fraction=0.5
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[98.0, 106.0, 108.0],
        highs=[200.0, 109.0, 110.0],
        lows=[1.0, 91.0, 104.0],
        closes=[100.0, 97.0, 105.0],
        window=window,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        partial_exits=(partial,)
    )

    assert [fill.price for fill in lifecycle.exits] == [106.0, 95.0]
    assert [fill.position for fill in lifecycle.exits] == [1, 1]
    assert lifecycle.max_favorable_r == 0.0


def test_target_only_bar_keeps_trigger_partials_up_to_target() -> None:
    rules = (
        PartialExit(trigger_r=0.5, fraction=0.1, execution_at="close"),
        PartialExit(trigger_r=1.0, fraction=0.2),
        PartialExit(trigger_r=3.0, fraction=0.3),
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 101.0, 101.0],
        highs=[130.0, 104.0, 104.0],
        lows=[96.0, 96.0, 96.0],
        closes=[121.0, 102.0, 102.0],
        window=_FULL_WINDOW,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        take_profit_price=110.0,
        partial_exits=rules
    )

    assert [fill.price for fill in lifecycle.exits] == [105.0, 110.0]
    assert [fill.fraction for fill in lifecycle.exits] == [0.2, 0.8]
    assert lifecycle.exits[-1].reason == "take_profit"


@pytest.mark.parametrize(
    argnames=("tie_break", "expected_reason", "expected_price"),
    argvalues=[
        ("stop_loss", "stop_loss", 95.0),
        ("take_profit", "take_profit", 105.0),
        ("closest_to_open", "stop_loss", 95.0),
    ]
)
def test_simultaneous_full_levels_follow_the_selected_policy(
    tie_break: str,
    expected_reason: str,
    expected_price: float
) -> None:
    partial = PartialExit(
        trigger_r=0.5,
        fraction=0.25
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 101.0, 101.0],
        highs=[108.0, 104.0, 104.0],
        lows=[91.0, 96.0, 96.0],
        closes=[101.0, 102.0, 102.0],
        window=_FULL_WINDOW,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        take_profit_price=105.0,
        partial_exits=(partial,),
        tie_break=tie_break
    )
    assert len(lifecycle.exits) == 1
    assert lifecycle.exits[0].reason == expected_reason
    assert lifecycle.exits[0].price == expected_price


def test_lock_rules_tighten_in_order_then_apply_to_following_bars() -> None:
    locks = (
        StopLock(trigger_r=1.0, lock_r=0.0),
        StopLock(trigger_r=1.5, lock_r=0.5),
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 104.0, 101.0],
        highs=[106.0, 109.0, 103.0],
        lows=[98.0, 102.0, 100.0],
        closes=[105.0, 107.0, 102.0],
        window=_FULL_WINDOW,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        stop_locks=locks
    )
    assert lifecycle.effective_stop_price == 102.5
    assert lifecycle.exits[0].position == 2
    assert lifecycle.exits[0].price == 101.0
    assert lifecycle.exits[0].reason == "profit_lock_stop"


def test_horizon_has_no_next_open_fill_or_stop_update_after_last_close() -> None:
    window = ExecutionWindow(
        entry_position=0,
        first_exposed_position=1,
        stop_position=2
    )
    partial = PartialExit(
        trigger_r=1.0,
        fraction=0.5,
        execution_at="next_open"
    )
    lock = StopLock(
        trigger_r=1.0,
        lock_r=0.0
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[np.nan, 103.0, 199.0],
        highs=[np.nan, 107.0, 200.0],
        lows=[np.nan, 98.0, 1.0],
        closes=[100.0, 106.0, 155.0],
        window=window,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        partial_exits=(partial,),
        stop_locks=(lock,)
    )

    assert lifecycle.effective_stop_price == 95.0
    assert lifecycle.exits == (
        TradeExit(position=1, price=106.0, fraction=1.0, reason="max_holding_close"),
    )


def test_stop_side_and_total_partial_fraction_are_checked_at_the_boundary() -> None:
    prices = [100.0, 100.0, 100.0]
    with pytest.raises(expected_exception=ValueError, match="adverse"):
        simulate_trade_lifecycle(
            opens=prices,
            highs=prices,
            lows=prices,
            closes=prices,
            window=_FULL_WINDOW,
            side="long",
            entry_price=100.0,
            initial_stop_price=105.0
        )
    rules = (
        PartialExit(trigger_r=1.0, fraction=0.6),
        PartialExit(trigger_r=2.0, fraction=0.5),
    )
    with pytest.raises(expected_exception=ValueError, match="sum to at most 1"):
        simulate_trade_lifecycle(
            opens=prices,
            highs=prices,
            lows=prices,
            closes=prices,
            window=_FULL_WINDOW,
            side="long",
            entry_price=100.0,
            initial_stop_price=95.0,
            partial_exits=rules
        )


def test_trigger_fills_before_close_and_each_rule_fires_once() -> None:
    at_close = PartialExit(
        trigger_r=0.5,
        fraction=0.2,
        execution_at="close"
    )
    at_trigger = PartialExit(
        trigger_r=1.0,
        fraction=0.3
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 104.0, 106.0],
        highs=[106.0, 107.0, 111.0],
        lows=[98.0, 99.0, 102.0],
        closes=[101.0, 105.0, 109.0],
        window=_FULL_WINDOW,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        partial_exits=(at_close, at_trigger)
    )

    assert [fill.position for fill in lifecycle.exits] == [0, 0, 2]
    assert [fill.price for fill in lifecycle.exits] == [105.0, 101.0, 109.0]
    assert [fill.fraction for fill in lifecycle.exits] == [0.3, 0.2, 0.5]


def test_partials_can_close_the_whole_position_at_the_next_open() -> None:
    at_trigger = PartialExit(
        trigger_r=0.5,
        fraction=0.25
    )
    at_next_open = PartialExit(
        trigger_r=1.0,
        fraction=0.75,
        execution_at="next_open"
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 107.0, np.nan],
        highs=[108.0, np.nan, np.nan],
        lows=[98.0, np.nan, np.nan],
        closes=[104.0, np.nan, np.nan],
        window=_FULL_WINDOW,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        partial_exits=(at_trigger, at_next_open)
    )

    assert lifecycle.bars_held == 2
    assert [fill.position for fill in lifecycle.exits] == [0, 1]
    assert [fill.price for fill in lifecycle.exits] == [102.5, 107.0]
    assert [fill.fraction for fill in lifecycle.exits] == [0.25, 0.75]
