from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from systematic_trading.portfolio import covariance_matrix, portfolio_volatility, rolling_covariance
from systematic_trading.risk import risk_budget_exposure, volatility_target_leverage


@pytest.mark.parametrize(
    argnames=("ddof", "expected_values"),
    argvalues=[
        (0, [[14 / 9, 1.5], [1.5, 1.0]]),
        (1, [[7 / 3, 3.0], [3.0, 2.0]]),
        (2, [[14 / 3, np.nan], [np.nan, np.nan]]),
    ]
)
def test_pairwise_covariance_normalizes_each_pair_by_its_own_count(
    ddof: int,
    expected_values: list[list[float]]
) -> None:
    assets = pd.Index(
        data=["B", "A"],
        name="asset"
    )
    returns = pd.DataFrame(
        data=[[1.0, 1.0], [2.0, np.inf], [4.0, 3.0]],
        columns=assets
    )
    original = returns.copy(deep=True)
    expected = pd.DataFrame(
        data=expected_values,
        index=assets,
        columns=assets
    )

    result = covariance_matrix(
        returns=returns,
        ddof=ddof
    )
    assert_frame_equal(left=result, right=expected)
    assert_frame_equal(left=returns, right=original)


def test_complete_case_covariance_and_minimum_pair_support() -> None:
    returns = pd.DataFrame(data={"A": [1.0, 2.0, 4.0], "B": [1.0, np.nan, 3.0]})
    expected_complete = pd.DataFrame(
        data=[[4.5, 3.0], [3.0, 2.0]],
        index=returns.columns,
        columns=returns.columns
    )
    expected_minimum = pd.DataFrame(
        data=[[7 / 3, np.nan], [np.nan, np.nan]],
        index=returns.columns,
        columns=returns.columns
    )

    complete = covariance_matrix(
        returns=returns,
        missing="complete"
    )
    minimum = covariance_matrix(
        returns=returns,
        min_observations=3
    )

    assert_frame_equal(left=complete, right=expected_complete)
    assert_frame_equal(left=minimum, right=expected_minimum)


def test_population_covariance_with_one_overlap_is_zero() -> None:
    returns = pd.DataFrame(data={"A": [2.0, np.nan], "B": [1.0, 5.0], "C": [np.nan, 8.0]})
    expected = pd.DataFrame(
        data=[[0.0, 0.0, np.nan], [0.0, 4.0, 0.0], [np.nan, 0.0, 0.0]],
        index=returns.columns,
        columns=returns.columns
    )

    result = covariance_matrix(
        returns=returns,
        ddof=0
    )

    assert_frame_equal(left=result, right=expected)


def test_rolling_covariance_uses_lagged_positions_on_caller_axis() -> None:
    returns = pd.DataFrame(
        data={"B": [1, 2, 4, 7, 11, 21, 22], "A": [4, 2, 0, 0, 5, 2, 1]},
        index=[6, 2, 2, 8, 0, 5, 7]
    )
    changed_future = returns.copy(deep=True)
    changed_future.iloc[3:] = 1_000
    expected_first = pd.DataFrame(
        data=[[0.5, -1.0], [-1.0, 2.0]],
        index=returns.columns,
        columns=returns.columns
    )
    expected_second = pd.DataFrame(
        data=[[19 / 3, -7 / 3], [-7 / 3, 4 / 3]],
        index=returns.columns,
        columns=returns.columns
    )

    result = rolling_covariance(
        returns=returns,
        window=3,
        min_periods=2,
        lag=1,
        step=2
    )
    future_result = rolling_covariance(
        returns=changed_future,
        window=3,
        min_periods=2,
        lag=1,
        step=2
    )

    assert list(result) == [2, 4, 6]
    assert_frame_equal(left=result[2], right=expected_first)
    assert_frame_equal(left=result[4], right=expected_second)
    assert_frame_equal(left=result[2], right=future_result[2])


def test_rolling_covariance_preserves_warmup_and_sparse_observation_support() -> None:
    returns = pd.DataFrame(data={"A": [1.0, 2.0, 3.0], "B": [1.0, np.nan, 3.0]})

    result = rolling_covariance(
        returns=returns,
        window=3
    )
    no_history = rolling_covariance(
        returns=returns,
        window=3,
        lag=1
    )

    assert list(result) == [2]
    assert result[2].loc["A", "A"] == 1.0
    assert result[2].loc["B"].isna().all()
    assert no_history == {}


def test_portfolio_volatility_supports_signed_weights_and_explicit_units() -> None:
    assets = ["B", "A"]
    covariance = pd.DataFrame(
        data=[[0.04, 0.01], [0.01, 0.09]],
        index=assets,
        columns=assets
    )
    weights = pd.Series(
        data=[1.0, -0.5],
        index=assets
    )

    result = portfolio_volatility(
        weights=weights,
        covariance=covariance
    )
    annualized = portfolio_volatility(
        weights=weights,
        covariance=covariance,
        periods_per_year=16
    )

    assert result == pytest.approx(expected=np.sqrt(0.0525))
    assert annualized == pytest.approx(expected=np.sqrt(0.84))


@pytest.mark.parametrize(
    argnames=("matrix", "asset_labels", "message"),
    argvalues=[
        ([[1.0, 0.0], [0.0, 1.0]], ["B", "A"], "axes"),
        ([[1.0, 0.1], [0.0, 1.0]], ["A", "B"], "symmetric"),
        ([[1.0, -2.0], [-2.0, 1.0]], ["A", "B"], "projected variance"),
        ([[1.0, np.nan], [np.nan, 1.0]], ["A", "B"], "finite"),
    ]
)
def test_portfolio_volatility_rejects_incompatible_input(
    matrix: list[list[float]],
    asset_labels: list[str],
    message: str
) -> None:
    weights = pd.Series(data={"A": 1.0, "B": 1.0})
    covariance = pd.DataFrame(
        data=matrix,
        index=asset_labels,
        columns=asset_labels
    )

    with pytest.raises(expected_exception=ValueError, match=message):
        portfolio_volatility(
            weights=weights,
            covariance=covariance
        )


def test_sizing_composes_with_supplied_portfolio_volatility() -> None:
    weights = pd.Series(data={"A": 1.0})
    covariance = pd.DataFrame(
        data=[[0.04]],
        index=["A"],
        columns=["A"]
    )
    volatility = portfolio_volatility(
        weights=weights,
        covariance=covariance
    )

    leverage = volatility_target_leverage(
        volatility=volatility,
        target_volatility=0.1
    )
    exposure = risk_budget_exposure(
        stop_distance=0.01,
        risk_budget=0.004,
        max_leverage=0.25
    )

    assert leverage == 0.5
    assert exposure == 0.25


def test_sizing_preserves_series_index_name_and_invalid_values() -> None:
    distance = pd.Series(
        data=[0.02, 0.001, 0.0, -0.01, np.inf, -np.inf, None],
        index=[9, 9, 7, 5, 3, 1, 0],
        name="distance",
        dtype="Float64"
    )
    original = distance.copy(deep=True)
    expected = pd.Series(
        data=[0.1, 1.0, np.nan, np.nan, np.nan, np.nan, np.nan],
        index=distance.index,
        name=distance.name
    )

    result = risk_budget_exposure(
        stop_distance=distance,
        risk_budget=0.002,
        max_leverage=1.0
    )

    assert_series_equal(left=result, right=expected)
    assert_series_equal(left=distance, right=original)


def test_zero_budget_and_overflow_follow_same_scalar_and_series_rules() -> None:
    tiny = float(np.nextafter(0.0, 1.0))
    uncapped = volatility_target_leverage(
        volatility=tiny,
        target_volatility=1.0
    )
    capped = volatility_target_leverage(
        volatility=pd.Series(data=[tiny, 0.0]),
        target_volatility=1.0,
        max_leverage=2.0
    )
    zero_budget = volatility_target_leverage(
        volatility=pd.Series(data=[0.2, np.nan]),
        target_volatility=0.0
    )

    assert np.isnan(uncapped)
    assert_series_equal(
        left=capped,
        right=pd.Series(data=[2.0, np.nan])
    )
    assert_series_equal(
        left=zero_budget,
        right=pd.Series(data=[0.0, np.nan])
    )


@pytest.mark.parametrize(argnames="risk_budget", argvalues=[-1.0, np.inf, np.nan, True])
def test_invalid_risk_budget_is_rejected(risk_budget: float) -> None:
    with pytest.raises(expected_exception=ValueError, match="risk_budget"):
        risk_budget_exposure(
            stop_distance=0.1,
            risk_budget=risk_budget
        )
