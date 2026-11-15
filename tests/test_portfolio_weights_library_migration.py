from __future__ import annotations

import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from systematic_trading.portfolio import (
    cap_gross_leverage,
    cap_group_leverage,
    cap_weight_turnover,
    clip_weight_bounds,
    rebalance_net_exposure,
    weight_exposures,
    weight_turnover,
)


def test_weight_exposures_are_signed_and_absolute_sums() -> None:
    weights = pd.Series(data={"Z": 0.75, "A": -0.5, "C": 0.125})
    assert weight_exposures(weights=weights) == {
        "net_exposure": 0.375,
        "gross_exposure": 1.375,
    }
    empty = pd.Series(dtype=float)
    assert weight_exposures(weights=empty) == {"net_exposure": 0.0, "gross_exposure": 0.0}


def test_turnover_counts_the_full_sign_flip_and_both_trade_legs() -> None:
    previous = pd.Series(data={"A": 0.5, "B": 0.25, "C": 0.0})
    target = pd.Series(data={"A": -0.25, "B": 0.0, "C": 0.25})

    turnover = weight_turnover(
        weights=target,
        previous_weights=previous
    )

    assert turnover == 1.25


def test_clip_and_gross_cap_preserve_labels_and_inputs() -> None:
    weights = pd.Series(
        data={10: 0.75, 5: -1.25, 8: 0.0},
        name="proposal"
    )
    original = weights.copy(deep=True)
    clipped = clip_weight_bounds(
        weights=weights,
        min_weight=-0.5,
        max_weight=1.0
    )
    capped = cap_gross_leverage(
        weights=clipped,
        max_gross_leverage=0.625
    )

    assert_series_equal(
        left=clipped,
        right=pd.Series(data={10: 0.75, 5: -0.5, 8: 0.0}, name="proposal")
    )
    expected = pd.Series(
        data={10: 0.375, 5: -0.25, 8: 0.0},
        name="proposal"
    )
    assert_series_equal(left=capped, right=expected)
    assert_series_equal(left=weights, right=original)


def test_group_caps_match_original_labels_and_preserve_other_weights() -> None:
    weights = pd.Series(data={1: -0.5, "1": 0.625, 2: 0.5, "ungrouped": 0.25})
    original = weights.copy(deep=True)
    groups = {1: "sector", 2: "sector", "1": "another"}
    caps = {"sector": 0.5, "absent": 0.0}
    expected = pd.Series(data={1: -0.25, "1": 0.625, 2: 0.25, "ungrouped": 0.25})

    result = cap_group_leverage(
        weights=weights,
        asset_to_group=groups,
        group_max_exposure=caps
    )

    assert_series_equal(left=result, right=expected)
    assert_series_equal(left=weights, right=original)
    assert groups == {1: "sector", 2: "sector", "1": "another"}
    assert caps == {"sector": 0.5, "absent": 0.0}


def test_turnover_cap_interpolates_and_uses_target_metadata() -> None:
    assets = pd.Index(
        data=["A", "B"],
        name="asset"
    )
    target = pd.Series(
        data=[-0.5, 0.5],
        index=assets,
        name="target"
    )
    previous = pd.Series(
        data=[0.5, 0.0],
        index=assets.rename(name="prior_asset"),
        name="previous"
    )
    original_target = target.copy(deep=True)
    original_previous = previous.copy(deep=True)

    capped = cap_weight_turnover(
        weights=target,
        previous_weights=previous,
        turnover_limit=0.75
    )

    expected = pd.Series(
        data=[0.0, 0.25],
        index=assets,
        name="target"
    )
    assert_series_equal(left=capped, right=expected)
    assert_series_equal(left=target, right=original_target)
    assert_series_equal(left=previous, right=original_previous)


def test_zero_caps_and_satisfied_caps() -> None:
    weights = pd.Series(data={"A": 0.75, "B": -0.25})
    current = cap_gross_leverage(
        weights=weights,
        max_gross_leverage=1.0
    )
    zero = cap_gross_leverage(
        weights=weights,
        max_gross_leverage=0.0
    )
    unchanged = cap_weight_turnover(
        weights=weights,
        previous_weights=pd.Series(data={"A": -0.5, "B": 0.5}),
        turnover_limit=0.0
    )

    assert_series_equal(left=current, right=weights)
    assert_series_equal(left=zero, right=pd.Series(data={"A": 0.0, "B": 0.0}))
    assert_series_equal(left=unchanged, right=pd.Series(data={"A": -0.5, "B": 0.5}))


@pytest.mark.parametrize(
    argnames=("target_net", "expected_values"),
    argvalues=[
        (0.75, {"A": 0.4375, "B": 0.3125}),
        (-0.75, {"A": -0.25, "B": -0.5}),
        (1.0, {"A": 0.5, "B": 0.5}),
        (-1.5, {"A": -0.75, "B": -0.75}),
    ]
)
def test_net_rebalance_uses_directional_headroom(
    target_net: float,
    expected_values: dict[str, float]
) -> None:
    weights = pd.Series(data={"A": 0.25, "B": -0.25})
    original = weights.copy(deep=True)

    adjusted = rebalance_net_exposure(
        weights=weights,
        target_net_exposure=target_net,
        min_weight=-0.75,
        max_weight=0.5
    )

    assert_series_equal(left=adjusted, right=pd.Series(data=expected_values))
    assert_series_equal(left=weights, right=original)


@pytest.mark.parametrize(argnames="invalid", argvalues=[float("nan"), float("inf"), float("-inf")])
def test_nonfinite_weight_is_rejected(invalid: float) -> None:
    with pytest.raises(expected_exception=ValueError, match="finite"):
        weight_exposures(weights=pd.Series(data=[invalid]))


def test_turnover_requires_identical_weight_axes() -> None:
    current = pd.Series(data={"A": 0.75, "B": -0.25})
    for previous in (
        pd.Series(data={"B": -0.25, "A": 0.75}),
        pd.Series(data={"A": 0.75}),
        pd.Series(data={"A": 0.75, "C": -0.25}),
    ):
        with pytest.raises(expected_exception=ValueError, match="identical asset axes"):
            weight_turnover(
                weights=current,
                previous_weights=previous
            )
    with pytest.raises(expected_exception=ValueError, match="unique asset"):
        weight_exposures(
            weights=pd.Series(
                data=[0.25, 0.5],
                index=["A", "A"]
            )
        )


def test_bounds_and_targets_fail_for_infeasible_arguments() -> None:
    weights = pd.Series(data={"A": 0.25, "B": -0.25})
    with pytest.raises(expected_exception=ValueError, match="min_weight"):
        clip_weight_bounds(
            weights=weights,
            min_weight=0.5,
            max_weight=0.25
        )
    with pytest.raises(expected_exception=ValueError, match="input weights"):
        rebalance_net_exposure(
            weights=weights,
            target_net_exposure=0.5,
            min_weight=0.0,
            max_weight=0.5
        )
    with pytest.raises(expected_exception=ValueError, match="unreachable"):
        rebalance_net_exposure(
            weights=weights,
            target_net_exposure=1.25,
            min_weight=-0.5,
            max_weight=0.5
        )


def test_invalid_caps_and_overflow_raise() -> None:
    weights = pd.Series(data={"A": 0.25, "B": -0.25})
    with pytest.raises(expected_exception=ValueError, match="turnover_limit"):
        cap_weight_turnover(
            weights=weights,
            previous_weights=weights,
            turnover_limit=-0.5
        )
    with pytest.raises(expected_exception=ValueError, match="group_max_exposure"):
        cap_group_leverage(
            weights=weights,
            asset_to_group={"A": "sector"},
            group_max_exposure={"sector": float("inf")}
        )
    with pytest.raises(expected_exception=ValueError, match="gross exposure"):
        cap_gross_leverage(
            weights=pd.Series(data=[1e308, 1e308]),
            max_gross_leverage=1.0
        )
