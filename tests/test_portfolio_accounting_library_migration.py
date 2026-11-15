from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from systematic_trading.portfolio import portfolio_pnl, weight_transition_counts


def test_pnl_uses_prior_weights_and_current_turnover_in_supplied_row_order() -> None:
    labels = pd.Index(data=["later", "earlier", "earlier"])
    weights = pd.DataFrame(
        data={"X": [0.5, -0.25, 0.25], "Y": [0.25, 0.25, 0.25]},
        index=labels
    )
    returns = pd.DataFrame(
        data={"X": [0.7, 0.2, -0.4], "Y": [-0.8, 0.04, 0.08]},
        index=labels
    )
    original_weights = weights.copy(deep=True)
    original_returns = returns.copy(deep=True)

    pnl = portfolio_pnl(
        weights=weights,
        asset_returns=returns,
        cost_per_turnover=0.01,
        slippage_per_turnover=0.01,
        liquidate_at_end=True
    )

    assert pnl.turnover.tolist() == [0.75, 0.75, 0.5]
    assert pnl.gross_returns.tolist() == pytest.approx(expected=[0.0, 0.11, 0.12])
    assert pnl.costs.tolist() == pytest.approx(expected=[0.015, 0.015, 0.01])
    assert pnl.net_returns.tolist() == pytest.approx(expected=[-0.015, 0.095, 0.11])
    assert pnl.equity.tolist() == pytest.approx(expected=[0.985, 1.078575, 1.19721825])
    assert pnl.terminal_liquidation_turnover == 0.5
    assert pnl.terminal_open_exposure == 0.0
    assert pnl.applied_weights.iloc[-1].eq(other=0.0).all()
    assert pnl.equity.index.equals(labels)
    assert_frame_equal(left=weights, right=original_weights)
    assert_frame_equal(left=returns, right=original_returns)


def test_missing_return_policy_uses_held_exposure() -> None:
    weights = pd.DataFrame(data={"X": [1.0, 0.0, 0.0], "Y": [0.0, 0.0, 1.0]})
    returns = pd.DataFrame(data={"X": [np.nan, np.nan, 0.3], "Y": [0.0, 0.0, np.inf]})

    with pytest.raises(expected_exception=ValueError, match="while positions were open at 1"):
        portfolio_pnl(
            weights=weights,
            asset_returns=returns
        )
    with pytest.raises(expected_exception=ValueError, match="encountered at 0"):
        portfolio_pnl(
            weights=weights,
            asset_returns=returns,
            missing_return_policy="raise"
        )

    pnl = portfolio_pnl(
        weights=weights,
        asset_returns=returns,
        missing_return_policy="fill_zero"
    )
    assert pnl.gross_returns.tolist() == [0.0, 0.0, 0.0]
    assert pnl.terminal_open_exposure == 1.0


def test_pnl_is_causal_for_return_and_weight_changes_in_later_rows() -> None:
    weights = pd.DataFrame(data={"A": [0.5, 0.75, 0.5, 0.0]})
    returns = pd.DataFrame(data={"A": [0.3, 0.2, 0.1, -0.2]})
    changed_weights = weights.copy(deep=True)
    changed_returns = returns.copy(deep=True)
    changed_weights.iloc[2:] = -0.75
    changed_returns.iloc[2:] = -0.5

    base = portfolio_pnl(
        weights=weights,
        asset_returns=returns,
        cost_per_turnover=0.01
    )
    changed = portfolio_pnl(
        weights=changed_weights,
        asset_returns=changed_returns,
        cost_per_turnover=0.01
    )

    assert changed.equity.iloc[:2].equals(base.equity.iloc[:2])
    assert changed.turnover.iloc[:2].equals(base.turnover.iloc[:2])


@pytest.mark.parametrize(
    argnames=("weights", "returns", "cost", "bankruptcy", "turnover", "gross", "charged"),
    argvalues=[
        ([1.0, 0.5, 0.5], [0.0, -1.5, np.nan], 0.0, 1, [1.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]),
        ([1.0, 0.5, 0.5], [0.0, np.nan, np.nan], 1.5, 0, [2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
    ]
)
def test_bankruptcy_stops_the_path_and_counts_closing_turnover(
    weights: list[float],
    returns: list[float],
    cost: float,
    bankruptcy: int,
    turnover: list[float],
    gross: list[float],
    charged: list[float]
) -> None:
    pnl = portfolio_pnl(
        weights=pd.DataFrame(data={"A": weights}),
        asset_returns=pd.DataFrame(data={"A": returns}),
        cost_per_turnover=cost
    )

    assert pnl.bankruptcy_position == bankruptcy
    assert pnl.turnover.tolist() == turnover
    assert pnl.gross_returns.tolist() == gross
    assert pnl.costs.tolist() == charged
    assert pnl.net_returns.iloc[bankruptcy] == -1.0
    assert pnl.equity.iloc[bankruptcy:].eq(other=0.0).all()
    assert pnl.terminal_open_exposure == 0.0


def test_pnl_requires_exact_axes_and_does_not_fill_weights() -> None:
    weights = pd.DataFrame(data={"A": [0.0, np.nan], "B": [0.0, 0.5]})
    with pytest.raises(expected_exception=ValueError, match="identical axes"):
        portfolio_pnl(
            weights=weights,
            asset_returns=weights.loc[:, ["B", "A"]]
        )
    with pytest.raises(expected_exception=ValueError, match="weights must be finite"):
        portfolio_pnl(
            weights=weights,
            asset_returns=weights
        )


def test_transition_counts_keep_resizes_distinct_from_entry_exit_legs() -> None:
    weights = pd.DataFrame(data={"A": [0.25, 0.5, -0.5, 0.0], "B": [0.0, 0.0, 0.5, 0.5]})
    assert weight_transition_counts(weights=weights) == {
        "position_change_count": 5,
        "rebalance_count": 4,
        "discrete_trade_count": 5,
    }
