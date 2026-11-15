"""Explicit future horizons, missing observations and fixed-cutoff label contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal

from systematic_trading import targets

PRIMITIVE_TARGETS = (
    "forward_return", "forward_return_from_returns", "future_realized_volatility",
    "threshold_labels", "quantile_labels",
)


@pytest.mark.parametrize("horizon,expected", [
    (1, [.1, -.1, .2, np.nan]),
    (2, [-.01, .08, np.nan, np.nan]),
])
@pytest.mark.parametrize("log", [False, True])
def test_forward_price_returns_known_horizons(horizon, expected, log) -> None:
    prices = pd.Series([100., 110., 99., 118.8], name="close")
    if log:
        expected = np.log1p(expected)
    result = targets.forward_return(prices, horizon=horizon, log=log)
    np.testing.assert_allclose(result, expected, equal_nan=True, atol=1e-15)
    assert result.name is None
    assert result.dtype == np.dtype("float64")


def test_forward_price_returns_never_fill_missing_endpoints_or_zero_denominators() -> None:
    prices = pd.Series([100., np.nan, 110., 0., 121., -121.])
    result = targets.forward_return(prices, horizon=1)
    np.testing.assert_allclose(result, [np.nan, np.nan, -1., np.nan, -2., np.nan], equal_nan=True)
    assert targets.forward_return(prices, horizon=2).iloc[0] == pytest.approx(.1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logged = targets.forward_return(prices, horizon=1, log=True)
    assert logged.isna().all()


@pytest.mark.parametrize("log", [False, True])
def test_supplied_returns_start_after_decision_time_and_require_complete_window(log) -> None:
    returns = pd.Series([np.nan, .1, -.1, .2, np.nan, .1])
    expected = [-.01, .08, np.nan, np.nan, np.nan, np.nan]
    if log:
        returns = np.log1p(returns)
        expected = np.log1p(expected)
    result = targets.forward_return_from_returns(returns, horizon=2, log=log)
    np.testing.assert_allclose(result, expected, equal_nan=True, atol=1e-15)
    assert result.index.equals(returns.index)


def test_compounded_returns_preserve_total_loss() -> None:
    result = targets.forward_return_from_returns(pd.Series([.9, -1., .2]), horizon=2)
    np.testing.assert_allclose(result, [-1., np.nan, np.nan], equal_nan=True)


def test_price_and_return_based_labels_agree_on_complete_data() -> None:
    prices = pd.Series([100., 110., 99., 118.8, 108.])
    simple_returns = prices / prices.shift(1) - 1.0
    log_returns = np.log(prices / prices.shift(1))
    for horizon in (1, 2, 4):
        assert_series_equal(
            targets.forward_return(prices, horizon=horizon),
            targets.forward_return_from_returns(simple_returns, horizon=horizon),
            check_exact=False, atol=1e-15, rtol=1e-15,
        )
        assert_series_equal(
            targets.forward_return(prices, horizon=horizon, log=True),
            targets.forward_return_from_returns(log_returns, horizon=horizon, log=True),
            check_exact=False, atol=1e-15, rtol=1e-15,
        )


def test_realized_volatility_uses_population_std_and_explicit_annualization() -> None:
    returns = pd.Series([0., .1, .3, -.1, .2])
    population = targets.future_realized_volatility(returns, horizon=2)
    np.testing.assert_allclose(population, [.1, .2, .15, np.nan, np.nan], equal_nan=True)
    assert_series_equal(targets.future_realized_volatility(returns, horizon=2, ddof=1), population * np.sqrt(2))
    assert_series_equal(targets.future_realized_volatility(returns, horizon=2, annualization_factor=16), population * 4)
    assert targets.future_realized_volatility(returns, horizon=2, ddof=2).isna().all()


def test_realized_volatility_does_not_skip_missing_future_returns() -> None:
    returns = pd.Series([np.nan, .1, .3, np.nan, .2])
    result = targets.future_realized_volatility(returns, horizon=2)
    np.testing.assert_allclose(result, [.1, np.nan, np.nan, np.nan, np.nan], equal_nan=True)


@pytest.mark.parametrize("name", ["forward_return", "forward_return_from_returns", "future_realized_volatility"])
def test_target_uses_no_observation_beyond_its_declared_horizon(name) -> None:
    values = pd.Series(np.arange(1, 17, dtype=float))
    changed = values.copy()
    changed.iloc[10:] *= 100
    fn = getattr(targets, name)
    original, modified = fn(values, horizon=3), fn(changed, horizon=3)
    assert_series_equal(original.iloc[:7], modified.iloc[:7], check_exact=True)
    assert not original.iloc[7:10].equals(modified.iloc[7:10])
    assert original.iloc[-3:].isna().all()


def test_threshold_labels_are_strict_and_keep_missing_values() -> None:
    values = pd.Series([-.1, 0., .1, np.nan, np.inf, -np.inf])
    expected = pd.Series([0., 0., 1., np.nan, 1., 0.], dtype="float32")
    assert_series_equal(targets.threshold_labels(values), expected)


def test_quantile_labels_use_inclusive_frozen_value_cutoffs() -> None:
    values = pd.Series([-.2, -.1, 0., .1, .2, np.nan])
    expected = pd.Series([0., 0., np.nan, 1., 1., np.nan], dtype="float32")
    assert_series_equal(targets.quantile_labels(values, low_value=-.1, high_value=.1), expected)


def test_appending_extreme_validation_values_cannot_refit_label_cutoffs() -> None:
    train = pd.Series([-.3, -.2, -.1, 0., .1, .2, .3])
    low, high = train.quantile([.25, .75])
    validation = pd.Series([-.2, 0., .2])
    original = targets.quantile_labels(validation, low_value=low, high_value=high)
    extended = targets.quantile_labels(
        pd.concat([validation, pd.Series([-1000., 1000.])], ignore_index=True),
        low_value=low, high_value=high,
    )
    assert_series_equal(original, extended.iloc[:3])
    assert_series_equal(original, pd.Series([0., np.nan, 1.], dtype="float32"))


@pytest.mark.parametrize("name", PRIMITIVE_TARGETS)
def test_targets_preserve_input_and_full_timezone_index(name) -> None:
    index = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC", name="time")
    values = pd.Series(np.arange(1, 9, dtype=float), index=index, name="source")
    before = values.copy(deep=True)
    kwargs = {"low_value": 2., "high_value": 6.} if name == "quantile_labels" else ({} if name == "threshold_labels" else {"horizon": 2})
    result = getattr(targets, name)(values, **kwargs)
    assert result.index.equals(index)
    assert result.name is None
    assert_series_equal(values, before)


@pytest.mark.parametrize("name", PRIMITIVE_TARGETS)
def test_empty_targets_keep_an_empty_index(name) -> None:
    values = pd.Series([], index=pd.DatetimeIndex([], tz="UTC", name="time"), dtype=float)
    kwargs = {"low_value": -.1, "high_value": .1} if name == "quantile_labels" else ({} if name == "threshold_labels" else {"horizon": 2})
    result = getattr(targets, name)(values, **kwargs)
    assert result.empty
    assert result.index.equals(values.index)


@pytest.mark.parametrize("name", ["forward_return", "forward_return_from_returns", "future_realized_volatility"])
@pytest.mark.parametrize("horizon", [True, False, 0, -1, 1.5, "2", np.nan])
def test_public_horizons_require_positive_integer_observation_counts(name, horizon) -> None:
    with pytest.raises(ValueError, match="horizon"):
        getattr(targets, name)(pd.Series([1., 2.]), horizon=horizon)


@pytest.mark.parametrize("name", ["forward_return", "forward_return_from_returns", "future_realized_volatility"])
def test_numpy_integer_horizon_and_long_horizon_are_supported(name) -> None:
    assert getattr(targets, name)(pd.Series([1., 2.]), horizon=np.int64(3)).isna().all()


@pytest.mark.parametrize("name", PRIMITIVE_TARGETS)
def test_public_targets_require_series(name) -> None:
    kwargs = {"low_value": -.1, "high_value": .1} if name == "quantile_labels" else ({} if name == "threshold_labels" else {"horizon": 2})
    with pytest.raises(TypeError, match="Series"):
        getattr(targets, name)([1., 2.], **kwargs)


@pytest.mark.parametrize("threshold", [True, np.nan, np.inf, "invalid"])
def test_threshold_must_be_finite(threshold) -> None:
    with pytest.raises(ValueError, match="threshold"):
        targets.threshold_labels(pd.Series([0., 1.]), threshold=threshold)


@pytest.mark.parametrize("low,high", [(1., 1.), (2., 1.), (np.nan, 1.), (-1., np.inf)])
def test_quantile_cutoffs_must_be_finite_and_ordered(low, high) -> None:
    with pytest.raises(ValueError):
        targets.quantile_labels(pd.Series([0., 1.]), low_value=low, high_value=high)


@pytest.mark.parametrize("factor", [0, -1, np.nan, np.inf, True])
def test_annualization_factor_is_validated_even_for_an_empty_window(factor) -> None:
    with pytest.raises(ValueError, match="annualization_factor"):
        targets.future_realized_volatility(pd.Series(dtype=float), horizon=2, annualization_factor=factor)


@pytest.mark.parametrize("ddof", [-1, 1.5, True])
def test_realized_volatility_rejects_invalid_ddof(ddof) -> None:
    with pytest.raises(ValueError, match="ddof"):
        targets.future_realized_volatility(pd.Series([.1, .2, .3]), horizon=2, ddof=ddof)
