"""Independent normalized-change and segmented EWM research contracts."""
from __future__ import annotations

import builtins
import os
import socket
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features
from systematic_trading.features import changes, moving_averages


def test_standardized_change_independent_uncertainty_and_covariance_values():
    source = pd.Series([1., 4., 10.])
    errors = pd.Series([3., 4., 3.])
    result = features.standardized_change(source, errors)
    expected = pd.DataFrame({"change": [np.nan, 3., 6.], "change_std": [np.nan, 5., 5.],
                             "change_z": [np.nan, .6, 1.2]})
    assert_frame_equal(result, expected, rtol=1e-15, atol=1e-15)
    correlated = features.standardized_change(source, errors, covariance=4.5)
    np.testing.assert_allclose(correlated.change_std, [np.nan, 4., 4.], equal_nan=True)
    np.testing.assert_allclose(correlated.change_z, [np.nan, .75, 1.5], equal_nan=True)
    stabilized = features.standardized_change(source, pd.Series([0., 0., 0.]), variance_epsilon=4.)
    np.testing.assert_allclose(stabilized.change_z, [np.nan, 1.5, 3.], equal_nan=True)
    assert features.standardized_change(source, pd.Series([0., 0., 0.])).change_z.isna().all()


def test_scaled_change_explicit_units_zero_denominator_and_continuity():
    source = pd.Series([1., 4., 10., 14.])
    scale = pd.Series([2., 2., 0., np.nan])
    result = features.scaled_change(source, scale)
    np.testing.assert_allclose(result, [np.nan, 1.5, np.nan, np.nan], equal_nan=True)
    assert result.dtype == np.dtype("float64") and result.name == "scaled_change"
    result = features.scaled_change(source, scale, epsilon=1., contiguous_bars=pd.Series([1., 2., 1., 2.]))
    np.testing.assert_allclose(result, [np.nan, 1., np.nan, np.nan], equal_nan=True)


def test_supplied_changes_do_not_recompute_the_difference(monkeypatch):
    source = pd.Series([1., 4., 10.], index=[2, 1, 1])
    given = pd.Series([np.nan, .5, 1.], index=source.index)
    before = source.copy(), given.copy()
    def forbidden(*args, **kwargs):raise AssertionError("Supplied change was recomputed")
    monkeypatch.setattr(changes, "_subtract", forbidden)
    scaled = features.scaled_change(source, pd.Series(2., index=source.index), change=given)
    standardized = features.standardized_change(source, pd.Series(1., index=source.index), change=given)
    np.testing.assert_allclose(scaled, [np.nan, .25, .5], equal_nan=True)
    assert_series_equal(standardized.change, given.rename("change"))
    assert_series_equal(source, before[0], check_exact=True)
    assert_series_equal(given, before[1], check_exact=True)


@pytest.mark.parametrize("name", ["scaled_change", "standardized_change"])
@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_invalid_change_periods(name, bad):
    source = pd.Series([1., 2., 3.])
    with pytest.raises(ValueError):getattr(features, name)(source, source, periods=bad)


def test_invalid_domains_alignment_and_covariance_bound():
    source = pd.Series([1., 2., 3.], index=[2, 1, 1])
    for name in ["scaled_change", "standardized_change"]:
        with pytest.raises(ValueError):getattr(features, name)(source, pd.Series([1., 2., 3.]))
        with pytest.raises(ValueError):getattr(features, name)(source, source*-1.)
    with pytest.raises(ValueError):features.standardized_change(source, source*0.+1., covariance=2.)
    with pytest.raises(ValueError):features.standardized_change(source, source, covariance=np.inf)
    with pytest.raises(ValueError):features.standardized_change(source, source, variance_epsilon=-1.)
    with pytest.raises(ValueError):features.scaled_change(source, source, epsilon=-1.)
    with pytest.raises(ValueError):features.scaled_change(source, source, contiguous_bars=source*.5)
    with pytest.raises(ValueError):features.standardized_change(source, source, change=source.reset_index(drop=True))


@pytest.mark.parametrize("name", ["scaled_change", "standardized_change"])
def test_changes_preserve_missing_rows_empty_inputs_and_future_prefix(name):
    source = pd.Series([1., 3., np.nan, 7., 8., 10.], index=[4, 3, 3, 2, 1, 0])
    scale = pd.Series(2., index=source.index)
    calculate = getattr(features, name)
    result = calculate(source, scale)
    assert result.index.equals(source.index)
    assert calculate(source.iloc[:0], scale.iloc[:0]).empty
    changed = source.copy()
    changed.iloc[4:] = -999.
    expected = calculate(changed, scale)
    if isinstance(result, pd.Series):assert_series_equal(result.iloc[:4], expected.iloc[:4], check_exact=True)
    else:assert_frame_equal(result.iloc[:4], expected.iloc[:4], check_exact=True)


def test_overflowed_scales_are_missing_not_zero_evidence():
    source = pd.Series([1., 2., 3.])
    huge = pd.Series(1e308, index=source.index)
    with np.errstate(over="ignore", invalid="ignore"):
        assert features.standardized_change(source, huge).change_z.isna().all()
        assert features.scaled_change(source, huge, epsilon=1e308).isna().all()


def test_ewm_independent_recursive_values_missing_and_restart():
    source = pd.Series([1., 3., np.nan, 7., 9.], index=[3, 2, 2, 1, 0], name="x")
    result = features.ewm_mean(source, span=3)
    np.testing.assert_allclose(result, [1., 2., np.nan, 16/3, 43/6], rtol=1e-15, equal_nan=True)
    carried = features.ewm_mean(source, span=3, preserve_missing=False)
    assert carried.iloc[2] == 2.
    reset = pd.Series([False, False, False, True, False], index=source.index)
    restarted = features.ewm_mean(source, span=3, reset=reset)
    np.testing.assert_allclose(restarted, [1., 2., np.nan, 7., 8.], equal_nan=True)
    ignored = features.ewm_mean(source, span=3, ignore_na=True)
    np.testing.assert_allclose(ignored, [1., 2., np.nan, 4.5, 6.75], equal_nan=True)
    assert result.index.equals(source.index) and result.name == source.name


@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("ignore_na", [False, True])
def test_frame_ewm_each_segment_matches_pandas_without_label_realignment(adjust, ignore_na):
    frame = pd.DataFrame({"a": [1., 2., np.nan, 4., 5.], "b": [np.nan, 4., 3., 2., 1.]}, index=[2, 1, 1, 0, 0])
    reset = pd.Series([True, False, False, True, False], index=frame.index)
    result = features.ewm_mean(frame, span=3, adjust=adjust, ignore_na=ignore_na, min_periods=2, reset=reset)
    expected = pd.concat([part.ewm(span=3, adjust=adjust, ignore_na=ignore_na, min_periods=2).mean().where(part.notna())
                          for part in [frame.iloc[:3], frame.iloc[3:]]])
    assert_frame_equal(result, expected, check_exact=True)
    assert features.ewm_mean(frame.iloc[:0], span=3).empty
    assert features.ewm_mean(frame.iloc[:, :0], span=3).shape == (5, 0)


@pytest.mark.parametrize("kwargs", [{"span": 0}, {"span": True}, {"span": 1.5}, {"span": 3, "min_periods": -1},
                                    {"span": 3, "adjust": 1}, {"span": 3, "ignore_na": 1},
                                    {"span": 3, "preserve_missing": 1}])
def test_ewm_invalid_parameters(kwargs):
    with pytest.raises(ValueError):features.ewm_mean(pd.Series([1., 2.]), **kwargs)


def test_ewm_reset_requires_matching_boolean_nonmissing_flags():
    source = pd.Series([1., 2., 3.], index=[2, 1, 1])
    for reset in [pd.Series([False]*3), pd.Series([0, 1, 0], index=source.index),
                  pd.Series([True, None, False], index=source.index, dtype="boolean")]:
        with pytest.raises(ValueError):features.ewm_mean(source, span=3, reset=reset)


def test_segmented_mean_calls_pandas_once_per_nonempty_segment(monkeypatch):
    calls = []
    original = pd.DataFrame.ewm
    def counted(self, *args, **kwargs):
        calls.append(len(self))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(pd.DataFrame, "ewm", counted)
    frame = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [2., 3., 4., 5.]})
    features.ewm_mean(frame, span=3, reset=pd.Series([False, False, True, False]))
    assert calls == [2, 2]


def test_new_tools_are_pure_without_io_environment_or_randomness(monkeypatch):
    source = pd.Series([1., 3., np.nan, 7.])
    scale = pd.Series(2., index=source.index)
    before = source.copy(), scale.copy()
    def forbidden(*args, **kwargs):raise AssertionError("Unexpected I/O or hidden state")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    for function in [lambda:features.ewm_mean(source, span=3),
                     lambda:features.scaled_change(source, scale),
                     lambda:features.standardized_change(source, scale)]:
        first, second = function(), function()
        if isinstance(first, pd.Series):assert_series_equal(first, second, check_exact=True)
        else:assert_frame_equal(first, second, check_exact=True)
    assert_series_equal(source, before[0], check_exact=True)
    assert_series_equal(scale, before[1], check_exact=True)
