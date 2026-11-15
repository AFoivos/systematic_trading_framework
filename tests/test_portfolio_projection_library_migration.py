from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from systematic_trading.portfolio import project_weights

pytest.importorskip(modname="scipy.optimize")


def test_projection_matches_closed_form_with_group_and_net_constraints() -> None:
    proposal = pd.Series(
        data={1: 0.8, "B": 0.1, 3: -0.4},
        name="proposal"
    )
    previous = pd.Series(data={1: 0.2, "B": 0.05, 3: -0.15})
    original = proposal.copy(deep=True)
    original_previous = previous.copy(deep=True)
    result = project_weights(
        weights=proposal,
        min_weight=-1.0,
        max_weight=1.0,
        max_gross_leverage=0.5,
        target_net_exposure=0.1,
        previous_weights=previous,
        turnover_limit=0.3,
        asset_to_group={1: "sector", 3: "sector"},
        group_max_exposure={"sector": 0.25}
    )

    expected = pd.Series(
        data={1: 23 / 120, "B": -1 / 30, 3: -7 / 120},
        name="proposal"
    )
    assert_series_equal(left=result, right=expected)
    assert_series_equal(left=proposal, right=original)
    assert_series_equal(left=previous, right=original_previous)


def test_projection_satisfies_turnover_at_absolute_value_kink() -> None:
    result = project_weights(
        weights=pd.Series(data={"A": 1.0, "B": -1.0}),
        min_weight=-0.6,
        max_weight=0.6,
        max_gross_leverage=0.6,
        target_net_exposure=0.0,
        previous_weights=pd.Series(data={"A": 0.2, "B": -0.05}),
        turnover_limit=0.15
    )
    assert_series_equal(
        left=result,
        right=pd.Series(data={"A": 0.2, "B": -0.2})
    )


def test_projection_supports_zero_caps_on_groups_and_turnover() -> None:
    proposal = pd.Series(data={"A": 1.0, "B": -1.0})
    previous = pd.Series(data={"A": 0.0, "B": 0.2})
    result = project_weights(
        weights=proposal,
        min_weight=-0.5,
        max_weight=0.5,
        previous_weights=previous,
        turnover_limit=0.0,
        asset_to_group={"A": "sector"},
        group_max_exposure={"sector": 0.0}
    )
    assert_series_equal(left=result, right=previous)


def test_projection_converges_when_optimal_weights_are_interior() -> None:
    result = project_weights(
        weights=pd.Series(data={"A": 0.5030028921980771, "B": 0.14940966029590674}),
        min_weight=-0.4,
        max_weight=0.4,
        max_gross_leverage=0.45,
        target_net_exposure=0.0,
        previous_weights=pd.Series(data={"A": -0.08819877344242033, "B": -0.12820617746047203}),
        turnover_limit=0.33640495090289235,
        asset_to_group={"B": "sector"},
        group_max_exposure={"sector": 0.19}
    )
    optimum = 0.17679661595108518
    assert_series_equal(
        left=result,
        right=pd.Series(data={"A": optimum, "B": -optimum}),
        atol=1e-8,
        rtol=0.0
    )


def test_projection_rejects_infeasible_constraints() -> None:
    with pytest.raises(expected_exception=ValueError, match="feasible optimum"):
        project_weights(
            weights=pd.Series(data={"A": 0.2, "B": 0.25}),
            min_weight=-0.5,
            max_weight=0.5,
            max_gross_leverage=0.3,
            target_net_exposure=0.4
        )


def test_projection_requires_previous_weights_for_turnover() -> None:
    with pytest.raises(expected_exception=ValueError, match="requires previous_weights"):
        project_weights(
            weights=pd.Series(data={"A": 0.2}),
            min_weight=-0.5,
            max_weight=0.5,
            turnover_limit=0.5
        )
