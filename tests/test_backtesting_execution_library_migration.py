from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from systematic_trading.backtesting import execution_price, execution_window, trade_pnl, turnover_cost


@pytest.mark.parametrize(
    argnames=("decision_at", "execution_at", "delay", "entry", "start", "stop"),
    argvalues=[
        ("close", "open", 1, 4, 4, 7),
        ("close", "close", 0, 3, 4, 7),
        ("open", "open", 0, 3, 3, 6),
        ("open", "close", 2, 5, 6, 9),
    ]
)
def test_execution_window_exposes_open_but_excludes_fill_bar_for_close(
    decision_at: str,
    execution_at: str,
    delay: int,
    entry: int,
    start: int,
    stop: int
) -> None:
    result = execution_window(
        decision_position=3,
        n_observations=12,
        decision_at=decision_at,
        execution_at=execution_at,
        delay=delay,
        holding_bars=3
    )

    assert result is not None
    assert (result.entry_position, result.first_exposed_position, result.stop_position) == (entry, start, stop)


def test_execution_window_tail_policies_are_explicit() -> None:
    full = execution_window(
        decision_position=3,
        n_observations=6,
        holding_bars=3
    )
    partial = execution_window(
        decision_position=3,
        n_observations=6,
        holding_bars=3,
        allow_partial_horizon=True
    )
    tail = execution_window(
        decision_position=3,
        n_observations=6
    )
    no_exposure = execution_window(
        decision_position=5,
        n_observations=6,
        execution_at="close",
        delay=0,
        allow_partial_horizon=True
    )

    assert full is None
    assert partial == tail
    assert partial is not None
    assert partial.stop_position == 6
    assert no_exposure is None


def test_execution_window_rejects_lookahead_and_invalid_positions() -> None:
    with pytest.raises(expected_exception=ValueError, match="cannot precede"):
        execution_window(
            decision_position=1,
            n_observations=5,
            decision_at="close",
            execution_at="open",
            delay=0
        )
    with pytest.raises(expected_exception=ValueError, match="supplied observation"):
        execution_window(
            decision_position=5,
            n_observations=5
        )


def test_execution_price_uses_the_requested_quote_and_slippage_convention() -> None:
    quote_buy = execution_price(
        order_side="buy",
        bid=99.0,
        ask=101.0,
        slippage=0.01
    )
    quote_sell = execution_price(
        order_side="sell",
        bid=99.0,
        ask=101.0
    )
    reference_sell = execution_price(
        order_side="sell",
        reference_price=95.0,
        bid=99.0,
        ask=101.0,
        slippage=0.02
    )
    reference_buy = execution_price(
        order_side="buy",
        reference_price=100.0,
        slippage=0.02
    )

    assert quote_buy == pytest.approx(expected=102.01)
    assert quote_sell == 99.0
    assert reference_sell == pytest.approx(expected=92.12)
    assert reference_buy == 102.0


def test_execution_price_checks_quote_and_side_inputs() -> None:
    with pytest.raises(expected_exception=ValueError, match="ask must be"):
        execution_price(
            order_side="sell",
            bid=100.0,
            ask=99.0
        )
    with pytest.raises(expected_exception=ValueError, match="supplied together"):
        execution_price(
            order_side="buy",
            ask=100.0
        )
    with pytest.raises(expected_exception=ValueError, match="positive finite"):
        execution_price(
            order_side="sell",
            reference_price=0.5,
            bid=99.0,
            ask=101.0
        )
    with pytest.raises(expected_exception=ValueError, match="less than 1"):
        execution_price(
            order_side="sell",
            reference_price=100.0,
            slippage=1.0
        )


def test_turnover_cost_keeps_supplied_units_and_series_metadata() -> None:
    turnover = pd.Series(
        data=[0.0, 0.25, 1.25],
        index=[9, 9, 2],
        name="traded"
    )
    original = turnover.copy(deep=True)
    expected = pd.Series(
        data=[0.0, 0.005, 0.025],
        index=turnover.index,
        name=turnover.name
    )

    cost = turnover_cost(
        turnover=turnover,
        rate=0.02
    )
    assert turnover_cost(turnover=0.0, rate=0.02) == 0.0
    assert_series_equal(left=cost, right=expected)
    assert_series_equal(left=turnover, right=original)


@pytest.mark.parametrize(
    argnames=("side", "raw_exit", "fill_entry", "fill_exit", "slippage_cost", "net"),
    argvalues=[
        ("long", 110.0, 101.0, 107.8, 0.01633663366336634, 0.03166336633663366),
        ("short", 90.0, 99.0, 91.8, 0.01363636363636364, 0.03436363636363636),
    ]
)
def test_roundtrip_separates_price_slippage_and_two_sided_commission(
    side: str,
    raw_exit: float,
    fill_entry: float,
    fill_exit: float,
    slippage_cost: float,
    net: float
) -> None:
    pnl = trade_pnl(
        entry_price=100.0,
        exit_price=raw_exit,
        side=side,
        size=0.5,
        commission_per_turnover=0.002,
        entry_slippage=0.01,
        exit_slippage=0.02,
        risk_distance=5.0
    )

    assert pnl.entry_price == pytest.approx(expected=fill_entry)
    assert pnl.exit_price == pytest.approx(expected=fill_exit)
    assert pnl.gross_return == pytest.approx(expected=0.05)
    assert pnl.commission == 0.002
    assert pnl.slippage == pytest.approx(expected=slippage_cost)
    assert pnl.net_return == pytest.approx(expected=net)
    assert pnl.gross_r == pytest.approx(expected=2.0)
    assert pnl.net_r == pytest.approx(expected=net / 0.025)
    assert pnl.transaction_cost_r == pytest.approx(expected=(slippage_cost + 0.002) / 0.025)


def test_roundtrip_reuses_entry_slippage_and_optional_risk_is_explicit() -> None:
    pnl = trade_pnl(
        entry_price=100.0,
        exit_price=100.0,
        side="long",
        entry_slippage=0.01
    )

    assert pnl.entry_price == 101.0
    assert pnl.exit_price == 99.0
    assert pnl.slippage == pytest.approx(expected=2.0 / 101.0)
    assert pnl.net_r is None


def test_roundtrip_rejects_underflowed_execution_price() -> None:
    with pytest.raises(expected_exception=ValueError, match="adjusted entry price"):
        trade_pnl(
            entry_price=5e-324,
            exit_price=1.0,
            side="short",
            entry_slippage=0.9
        )
