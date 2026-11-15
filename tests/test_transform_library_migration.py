"""Arithmetic, flags, rolling modes and trailing returns with explicit conventions."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal
from systematic_trading import features

NAMES = ("affine", "difference", "lag", "log_transform", "product", "ratio", "reciprocal", "threshold_flag", "rising_flag", "between_flag", "crossing_flag", "rolling_stat", "rolling_count", "lagged_return")


def calculate(name, series):
    calls = {
        "affine": ((series,), {"scale": 2., "offset": 1.}),
        "difference": ((series,), {"periods": 2}),
        "lag": ((series,), {"lag": 2}),
        "log_transform": ((series,), {}),
        "product": ((series, series * .5), {}),
        "ratio": ((series, series * .5), {}),
        "reciprocal": ((series,), {}),
        "threshold_flag": ((series,), {"threshold": 10.}),
        "rising_flag": ((series,), {}),
        "between_flag": ((series,), {"lower": 9., "upper": 11.}),
        "crossing_flag": ((series,), {"threshold": 10.}),
        "rolling_stat": ((series,), {"window": 3}),
        "rolling_count": ((series,), {"window": 3}),
        "lagged_return": ((series,), {"periods": 2}),
    }
    args, kwargs = calls[name]
    return getattr(features, name)(*args, **kwargs)


@pytest.mark.parametrize("name", NAMES)
def test_full_index_input_preservation_and_prefix_causality(name):
    s = pd.Series(10 + np.sin(np.arange(30)) + np.arange(30) / 100, index=pd.date_range("2025-01-01", periods=30, freq="h", tz="UTC"), name="price")
    before = s.copy(deep=True)
    changed = s.copy()
    changed.iloc[20:] *= 100
    result = calculate(name, s)
    assert result.index.equals(s.index)
    assert_series_equal(result.iloc[:20], calculate(name, changed).iloc[:20], check_exact=True)
    assert_series_equal(s, before)


@pytest.mark.parametrize("name", NAMES)
def test_empty_inputs_preserve_empty_index(name):
    s = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    result = calculate(name, s)
    assert result.empty and result.index.equals(s.index)


def test_arithmetic_units_dtypes_and_reference_difference():
    s = pd.Series([1., 3., 5.], name="x")
    np.testing.assert_allclose(features.affine(s, scale=2., offset=-1.), [1., 5., 9.])
    np.testing.assert_allclose(features.difference(s), [np.nan, 2., 2.], equal_nan=True)
    np.testing.assert_allclose(features.difference(s, s * .5, periods=-1), [.5, 1.5, 2.5])
    np.testing.assert_allclose(features.product(s, s), [1., 9., 25.])
    np.testing.assert_allclose(features.ratio(s, s, denominator_offset=1., subtract=1.), [-.5, -.25, -1 / 6], rtol=1e-6)
    for name in ["affine", "difference", "log_transform", "product", "ratio", "reciprocal"]:
        assert calculate(name, s).dtype == np.dtype("float32")
    integers = pd.Series([1, 2, 3], name="x")
    assert features.lag(integers, lag=0).dtype == integers.dtype
    np.testing.assert_allclose(features.lag(integers), [np.nan, 1., 2.], equal_nan=True)


def test_cleaning_and_zero_denominator_policies_are_not_silently_unified():
    s = pd.Series([np.nan, np.inf, 0., -2., 2.])
    np.testing.assert_allclose(features.reciprocal(s), [np.nan, np.nan, np.nan, -.5, .5], equal_nan=True)
    np.testing.assert_allclose(features.reciprocal(s, use_abs=True), [np.nan, np.nan, np.nan, .5, .5], equal_nan=True)
    assert features.product(s, s).iloc[:2].isna().all()
    ratio = features.ratio(s, pd.Series([1.] * 5))
    assert np.isinf(ratio.iloc[1])
    assert features.log_transform(s).iloc[:4].isna().all()
    assert features.log_transform(s).iloc[4] == pytest.approx(np.log(2.))


def test_binary_arithmetic_keeps_pandas_label_alignment():
    left = pd.Series([1., 2.], index=["a", "b"])
    right = pd.Series([3., 4.], index=["b", "c"])
    result = features.product(left, right)
    assert result.index.tolist() == ["a", "b", "c"]
    np.testing.assert_allclose(result, [np.nan, 6., np.nan], equal_nan=True)


def test_flag_boundaries_missing_values_and_crossing_equality():
    s = pd.Series([-1., 0., 1., np.nan, np.inf, -1., 0., 1.])
    np.testing.assert_array_equal(features.threshold_flag(s), [0, 0, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(features.threshold_flag(s, op="ne"), [1, 0, 1, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(features.rising_flag(s), [0, 1, 1, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(features.crossing_flag(s), [0, 0, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(features.crossing_flag(-s, direction="down"), [0, 0, 1, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(features.between_flag(s, lower=0, upper=1, inclusive="both"), [0, 1, 1, 0, 0, 0, 1, 1])
    for name in ["threshold_flag", "rising_flag", "between_flag", "crossing_flag"]:
        assert calculate(name, s).dtype == np.dtype("int8")


@pytest.mark.parametrize("mode,expected", [
    ("absolute_maximum", 3.), ("maximum", 3.), ("mean", 2 / 3),
    ("minimum", -2.), ("root_mean_square", np.sqrt(14 / 3)),
    ("standard_deviation", np.sqrt(38 / 9)), ("sum_values", 2.),
    ("variance", 38 / 9),
])
def test_known_rolling_modes_and_explicit_shift(mode, expected):
    s = pd.Series([1., -2., 3., 100.], name="x")
    result = features.rolling_stat(s, mode=mode, window=3, shift=1)
    assert result.iloc[:3].isna().all()
    assert result.iloc[-1] == pytest.approx(expected, rel=1e-6)
    assert result.name == f"x__{mode}"
    assert result.dtype == np.dtype("float32")


def test_rolling_count_counts_missing_values_without_external_backend():
    s = pd.Series([1., np.nan, 3., np.nan, np.nan, np.nan])
    np.testing.assert_allclose(features.rolling_count(s, window=3), [np.nan, np.nan, 2., 1., 1., 0.], equal_nan=True)


def test_lagged_return_keeps_index_and_masks_nonpositive_log_ratios():
    s = pd.Series([100., 110., 0., 121., -121., np.nan])
    with np.errstate(divide="ignore", invalid="ignore"):
        simple = features.lagged_return(s, periods=1)
        logged = features.lagged_return(s, periods=1, log=True)
    np.testing.assert_allclose(simple, [np.nan, .1, -1., np.inf, -2., np.nan], equal_nan=True)
    np.testing.assert_allclose(logged, [np.nan, np.log(1.1), np.nan, np.inf, np.nan, np.nan], equal_nan=True)
    assert simple.dtype == np.dtype("float64")
    assert simple.index.equals(s.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        assert_series_equal(logged.rename("same"), features.returns(s, log=True).rename("same"))


def test_multiperiod_returns_match_observation_lags_without_filling():
    s = pd.Series([100., np.nan, 110., 121.])
    np.testing.assert_allclose(features.lagged_return(s, periods=2), [np.nan, np.nan, .1, np.nan], equal_nan=True)


@pytest.mark.parametrize("name,kwargs", [
    ("affine", {"scale": np.nan}), ("log_transform", {"eps": -1}),
    ("lag", {"lag": -1}), ("difference", {"periods": -1}),
    ("rising_flag", {"periods": 0}), ("crossing_flag", {"direction": "invalid"}),
    ("between_flag", {"lower": 2, "upper": 1}), ("threshold_flag", {"op": "invalid"}),
    ("rolling_stat", {"window": 1}), ("rolling_count", {"window": 0}),
    ("lagged_return", {"periods": 0}),
])
def test_invalid_parameters_fail_explicitly(name, kwargs):
    with pytest.raises(ValueError):
        getattr(features, name)(pd.Series([1., 2., 3.]), **kwargs)
