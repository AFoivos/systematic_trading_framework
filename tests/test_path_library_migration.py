"""Independent path arithmetic, reference choices and strict trailing windows."""
from __future__ import annotations

import builtins
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal
from systematic_trading import evaluation, features


def test_relative_paths_do_not_infer_unit_capital():
    values = pd.Series([.5, .4, .6], name="equity")
    np.testing.assert_allclose(evaluation.drawdown_path(values), [0., -.2, 0.])
    np.testing.assert_allclose(evaluation.drawdown_path(values, initial_reference=1), [-.5, -.6, -.4])
    assert evaluation.max_drawdown(values) == -.6
    assert features.rolling_max_drawdown(values, window=3).iloc[-1] == pytest.approx(-.2)
    np.testing.assert_allclose(evaluation.drawup_path(values), [0., 0., .5])


def test_known_trailing_drawdown_and_drawup_results():
    values = pd.Series([4., 2., 3., 1., 4.])
    np.testing.assert_allclose(features.rolling_max_drawdown(values, window=3),
                               [np.nan, np.nan, -.5, -2/3, -2/3], equal_nan=True)
    np.testing.assert_allclose(features.rolling_max_drawup(values, window=3),
                               [np.nan, np.nan, .5, .5, 3.], equal_nan=True)
    np.testing.assert_allclose(evaluation.drawup_path(values, initial_reference=2), [1., 0., .5, 0., 3.])


def test_missing_path_observations_and_strict_rolling_windows_are_distinct():
    values = pd.Series([4., np.nan, 2., 3., 1.])
    np.testing.assert_allclose(evaluation.drawdown_path(values), [0., np.nan, -.5, -.25, -.75], equal_nan=True)
    result = features.rolling_max_drawdown(values, window=3)
    assert result.iloc[:4].isna().all()
    assert result.iloc[4] == pytest.approx(-2/3)
    assert features.rolling_max_drawdown(pd.Series([0., 1., 2.]), window=3).isna().all()


@pytest.mark.parametrize("name", ["drawdown_path", "drawup_path"])
def test_evaluation_paths_are_pure_causal_and_keep_empty_schema(name, monkeypatch):
    values = pd.Series([1., 3., np.nan, 2., 4.], index=pd.date_range("2025-01-01", periods=5, freq="h", tz="UTC"), name="x")
    before = values.copy(deep=True)
    fn = getattr(evaluation, name)
    full = fn(values)
    assert_series_equal(full.iloc[:3], fn(values.iloc[:3]), check_exact=True)
    assert fn(values.iloc[:0]).index.equals(values.index[:0])
    assert fn(values.iloc[:0]).dtype == np.dtype("float64")
    def forbidden(*args, **kwargs):
        raise AssertionError("Path calculation attempted filesystem access")
    monkeypatch.setattr(builtins, "open", forbidden)
    assert_series_equal(fn(values), full, check_exact=True)
    assert_series_equal(values, before, check_exact=True)


@pytest.mark.parametrize("name", ["rolling_max_drawdown", "rolling_max_drawup"])
def test_trailing_paths_argument_domain_and_empty_inputs(name):
    fn = getattr(features, name)
    empty = pd.Series(dtype=float)
    assert fn(empty, window=2).empty
    for window in [0, 1, True]:
        with pytest.raises(ValueError):
            fn(empty, window=window)


@pytest.mark.parametrize("name", ["drawdown_path", "drawup_path"])
def test_initial_reference_must_be_finite(name):
    for value in [np.nan, np.inf, True]:
        with pytest.raises(ValueError):
            getattr(evaluation, name)(pd.Series([1.]), initial_reference=value)
