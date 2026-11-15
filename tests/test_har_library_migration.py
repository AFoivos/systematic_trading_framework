"""Independent trailing HAR values, causality and shared-window contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from systematic_trading.features import har_design


@pytest.mark.parametrize("include_current", [True, False])
def test_frozen_design_values_and_warmup(include_current):
    values = pd.Series([1., 2., 3., 4.], index=pd.Index([3, 1, 1, 0], name="row"))
    expected = pd.DataFrame({"current": [1., 2., 3., 4.],
                             "mean_2": [np.nan, 1.5, 2.5, 3.5],
                             "mean_3": [np.nan, np.nan, 2., 3.]}, index=values.index)
    if not include_current:
        expected = expected.drop(columns="current")
    before = values.copy(deep=True)
    actual = har_design(values, windows=(2, 3), include_current=include_current)
    assert_frame_equal(actual, expected, check_exact=True)
    assert_series_equal(values, before, check_exact=True)
    assert (actual.dtypes == "float64").all()
    actual.iloc[-1, -1] = 999.
    assert_series_equal(values, before, check_exact=True)


def test_column_order_units_and_no_implicit_transform():
    values = pd.Series([-4., -2., 0., 2.])
    actual = har_design(values, windows=(3, 1, 2))
    assert list(actual) == ["current", "mean_3", "mean_1", "mean_2"]
    assert actual.current.tolist() == [-4., -2., 0., 2.]
    assert actual.mean_3.iloc[-1] == 0.
    assert actual.mean_2.iloc[-1] == 1.
    assert_frame_equal(har_design(values, windows=()), values.to_frame("current"))


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_are_missing_without_filling_or_dropping(bad):
    values = pd.Series([1., bad, 3., 4., 5.])
    result = har_design(values, windows=(2,))
    np.testing.assert_array_equal(result.current, [1., np.nan, 3., 4., 5.])
    np.testing.assert_array_equal(result.mean_2, [np.nan, np.nan, np.nan, 3.5, 4.5])
    assert len(result) == len(values)


def test_missing_warmup_empty_inputs_and_timestamp_metadata():
    index = pd.DatetimeIndex(["2025-01-03", "2025-01-01", None, "2025-01-01"],
                             tz="UTC", name="observation").as_unit("s")
    values = pd.Series([1., 2., 3., 4.], index=index)
    result = har_design(values, windows=(2, 8))
    assert result.index.equals(index) and result.index.unit == "s"
    assert result.mean_8.isna().all()
    assert result.mean_2.iloc[-1] == 3.5
    empty = har_design(values.iloc[:0], windows=(2, 8))
    assert empty.shape == (0, 3) and (empty.dtypes == "float64").all()
    assert empty.index.equals(index[:0])


@pytest.mark.parametrize("windows", [(0,), (-1,), (True,), (1.5,), (2, 2), "3", None, 3])
def test_invalid_windows_raise(windows):
    with pytest.raises(ValueError):
        har_design(pd.Series([1., 2.]), windows=windows)


def test_invalid_source_and_switch_raise():
    with pytest.raises(TypeError):
        har_design([1., 2.])
    with pytest.raises((TypeError, ValueError)):
        har_design(pd.Series(["invalid"]))
    with pytest.raises(ValueError):
        har_design(pd.Series([1.]), include_current=1)
    with pytest.raises(ValueError):
        har_design(pd.Series([1.]), windows=(), include_current=False)


def test_future_changes_and_appended_observations_cannot_change_prefix():
    values = pd.Series(np.arange(20, dtype=float))
    original = har_design(values, windows=(2, 4))
    changed = values.copy()
    changed.iloc[12:] = -10000.
    assert_frame_equal(original.iloc[:12], har_design(changed, windows=(2, 4)).iloc[:12], check_exact=True)
    assert_frame_equal(original.iloc[:12], har_design(values.iloc[:12], windows=(2, 4)), check_exact=True)


def test_each_mean_uses_existing_rolling_owner_once(monkeypatch):
    from systematic_trading.features import _rolling
    original = _rolling.rolling_values
    calls = []
    def counted(*args, **kwargs):
        calls.append((kwargs["statistic"], kwargs["window"], kwargs["min_periods"]))
        return original(*args, **kwargs)
    monkeypatch.setattr(_rolling, "rolling_values", counted)
    har_design(pd.Series(np.arange(12, dtype=float)), windows=(2, 5, 8))
    assert calls == [("mean", 2, 2), ("mean", 5, 5), ("mean", 8, 8)]
