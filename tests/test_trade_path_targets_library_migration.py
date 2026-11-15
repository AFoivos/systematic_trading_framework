from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from systematic_trading.backtesting import (
    ExecutionWindow,
    PartialExit,
    TradeExit,
    simulate_trade_lifecycle,
)
from systematic_trading.targets import trade_path_targets

_TWO_BARS = ExecutionWindow(
    entry_position=0,
    first_exposed_position=0,
    stop_position=2
)


def test_realized_r_uses_all_exit_fractions_and_one_initial_risk() -> None:
    partial = PartialExit(
        trigger_r=1.0,
        fraction=0.25
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 104.0],
        highs=[106.0, 115.0],
        lows=[98.0, 96.0],
        closes=[103.0, 111.0],
        window=_TWO_BARS,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        take_profit_price=110.0,
        partial_exits=(partial,)
    )
    result = trade_path_targets(
        lifecycle=lifecycle,
        commission_per_turnover=0.001
    )

    assert result.gross_r == pytest.approx(expected=1.75)
    assert result.realized_r == pytest.approx(expected=1.71)
    assert result.transaction_cost_r == pytest.approx(expected=0.04)
    assert result.target_before_stop == 1
    assert result.mfe_r == 2.0
    assert result.mae_r == -0.4
    assert result.label_position == 1


def test_label_timestamp_and_short_gap_excursion_use_known_exit_price() -> None:
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 109.0],
        highs=[102.0, np.nan],
        lows=[98.0, np.nan],
        closes=[99.0, np.nan],
        window=_TWO_BARS,
        side="short",
        entry_price=100.0,
        initial_stop_price=105.0,
        take_profit_price=90.0
    )
    result = trade_path_targets(lifecycle=lifecycle)

    assert result.gross_r == pytest.approx(expected=-1.8)
    assert result.realized_r == result.gross_r
    assert result.target_before_stop == 0
    assert result.mfe_r == 0.4
    assert result.mae_r == -1.8
    assert result.label_position == 1


def test_outcome_label_is_independent_of_friction_and_later_bars() -> None:
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, np.nan],
        highs=[112.0, np.nan],
        lows=[98.0, np.nan],
        closes=[110.0, np.nan],
        window=_TWO_BARS,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        take_profit_price=110.0
    )
    result = trade_path_targets(
        lifecycle=lifecycle,
        commission_per_turnover=0.08,
        entry_slippage=0.01,
        exit_slippage=0.02
    )

    assert result.target_before_stop == 1
    assert result.mfe_r == 2.0
    assert result.mae_r == 0.0
    assert result.gross_r == pytest.approx(expected=2.0)
    assert result.realized_r == pytest.approx(expected=-1.85346534653465)
    assert result.label_position == 0


@pytest.mark.parametrize(
    argnames=("target_price", "expected_label"),
    argvalues=[
        (120.0, 0),
        (None, None),
    ]
)
def test_positive_time_exit_and_absent_target_are_distinct(
    target_price: float | None,
    expected_label: int | None
) -> None:
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 102.0],
        highs=[104.0, 108.0],
        lows=[98.0, 101.0],
        closes=[101.0, 107.0],
        window=_TWO_BARS,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        take_profit_price=target_price
    )
    result = trade_path_targets(lifecycle=lifecycle)

    assert result.realized_r == pytest.approx(expected=1.4)
    assert result.target_before_stop == expected_label
    assert result.mfe_r == 1.6
    assert result.mae_r == -0.4
    assert result.label_position == 1


def test_fully_closed_partials_have_no_take_profit_fill_label() -> None:
    partial_exit = PartialExit(
        trigger_r=1.0,
        fraction=1.0
    )
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, np.nan],
        highs=[106.0, np.nan],
        lows=[98.0, np.nan],
        closes=[104.0, np.nan],
        window=_TWO_BARS,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0,
        take_profit_price=110.0,
        partial_exits=(partial_exit,)
    )
    result = trade_path_targets(lifecycle=lifecycle)

    assert result.realized_r == pytest.approx(expected=1.0)
    assert result.target_before_stop == 0
    assert result.label_position == 0


def test_incomplete_or_out_of_order_fills_are_rejected() -> None:
    lifecycle = simulate_trade_lifecycle(
        opens=[100.0, 102.0],
        highs=[104.0, 108.0],
        lows=[98.0, 101.0],
        closes=[101.0, 107.0],
        window=_TWO_BARS,
        side="long",
        entry_price=100.0,
        initial_stop_price=95.0
    )
    later = TradeExit(
        position=1,
        price=103.0,
        fraction=0.5,
        reason="partial_exit"
    )
    earlier = TradeExit(
        position=0,
        price=101.0,
        fraction=0.5,
        reason="partial_exit"
    )
    with pytest.raises(expected_exception=ValueError, match="entire original position"):
        trade_path_targets(lifecycle=replace(lifecycle, exits=(later,)))
    with pytest.raises(expected_exception=ValueError, match="ordered"):
        trade_path_targets(lifecycle=replace(lifecycle, exits=(later, earlier)))
