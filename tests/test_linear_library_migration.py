"""Independent linear/ridge values, immutable fits and point-in-time examples."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import builtins
import os
import socket

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from systematic_trading.features import har_design
from systematic_trading.models import LinearFit, fit_ridge, predict_linear


def observations():
    index = pd.Index([3, 1, 1, 0], name="row")
    X = pd.DataFrame({"a": [-1., -1., 1., 1.], "b": [-1., 1., -1., 1.]}, index=index)
    y = pd.Series([1., 9., 5., 13.], index=index, name="supplied_target")
    return X, y


@pytest.mark.parametrize("alpha,coefficients,expected", [
    (0., [2., 4.], [1., 9., 5., 13.]),
    (4., [1., 2.], [4., 8., 6., 10.]),
])
def test_frozen_orthogonal_ridge_values_and_unpenalized_intercept(alpha, coefficients, expected):
    X, y = observations()
    before = X.copy(deep=True), y.copy(deep=True)
    fitted = fit_ridge(X, y, alpha=alpha)
    assert isinstance(fitted, LinearFit)
    np.testing.assert_allclose(fitted.coefficients, coefficients, rtol=0, atol=1e-14)
    assert fitted.intercept == pytest.approx(7., abs=1e-14)
    assert fitted.feature_names == ("a", "b")
    assert fitted.training_rows == 4 and fitted.alpha == alpha and fitted.fit_intercept
    prediction = predict_linear(X, fitted)
    np.testing.assert_allclose(prediction, expected, rtol=0, atol=1e-14)
    assert prediction.name == "prediction" and prediction.dtype == np.dtype("float64")
    assert prediction.index.equals(X.index)
    assert_frame_equal(X, before[0], check_exact=True)
    assert_series_equal(y, before[1], check_exact=True)


def test_no_intercept_and_singular_ols_have_defined_minimum_norm_slopes():
    X = pd.DataFrame({"a": [1., 2., 3.], "duplicate": [1., 2., 3.]})
    y = pd.Series([2., 4., 6.])
    fit = fit_ridge(X, y, alpha=0., fit_intercept=False)
    np.testing.assert_allclose(fit.coefficients, [1., 1.], rtol=0, atol=1e-14)
    assert fit.intercept == 0. and not fit.fit_intercept
    np.testing.assert_allclose(predict_linear(X, fit), y, rtol=0, atol=1e-14)
    constant = fit_ridge(pd.DataFrame({"constant": [1., 1., 1.]}), y, alpha=0.)
    assert constant.coefficients == (0.,) and constant.intercept == 4.


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_empty_feature_sets_support_explicit_intercept_only_or_zero_model(fit_intercept):
    X = pd.DataFrame(index=pd.Index([3, 1, 1]))
    fitted = fit_ridge(X, pd.Series([2., 4., 6.], index=X.index), fit_intercept=fit_intercept)
    assert fitted.coefficients == ()
    assert fitted.intercept == (4. if fit_intercept else 0.)
    np.testing.assert_array_equal(predict_linear(X, fitted), [fitted.intercept]*3)


def test_very_large_penalty_does_not_remove_the_unpenalized_intercept():
    X, y = observations()
    fitted = fit_ridge(X, y, alpha=1e40)
    assert fitted.intercept == 7.
    np.testing.assert_allclose(fitted.coefficients, [0., 0.], rtol=0, atol=1e-30)
    np.testing.assert_allclose(predict_linear(X, fitted), [7.]*4, rtol=0, atol=1e-14)


def test_fitted_state_is_immutable_independent_and_not_changed_by_prediction():
    X, y = observations()
    fitted = fit_ridge(X, y)
    frozen = fitted
    with pytest.raises(FrozenInstanceError):
        fitted.intercept = 0.
    with pytest.raises(TypeError):
        fitted.coefficients[0] = 0.
    altered = X.copy()
    altered.iloc[:] = 999.
    predict_linear(altered, fitted)
    assert fitted == frozen == fit_ridge(X, y)
    X.iloc[:] = 123.
    y.iloc[:] = -123.
    assert fitted == frozen


@pytest.mark.parametrize("field", ["X", "y"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_policy_is_explicit_and_pairs_are_selected_positionally(field, bad):
    X, y = observations()
    if field == "X":
        X.iloc[1, 0] = bad
    else:
        y.iloc[1] = bad
    with pytest.raises(ValueError, match="nonfinite"):
        fit_ridge(X, y)
    fitted = fit_ridge(X, y, alpha=.1, missing="drop")
    reference = fit_ridge(X.iloc[[0, 2, 3]], y.iloc[[0, 2, 3]], alpha=.1)
    assert fitted == reference and fitted.training_rows == 3
    if field == "X":
        result = predict_linear(X, fitted)
        assert len(result) == 4 and pd.isna(result.iloc[1])


def test_all_missing_or_empty_training_rows_raise():
    with pytest.raises(ValueError, match="finite training row"):
        fit_ridge(pd.DataFrame({"a": [np.nan]}), pd.Series([1.]), missing="drop")
    with pytest.raises(ValueError, match="finite training row"):
        fit_ridge(pd.DataFrame({"a": pd.Series([], dtype=float)}), pd.Series([], dtype=float))


@pytest.mark.parametrize("alpha", [True, -1., np.inf, np.nan, "1"])
def test_invalid_alpha_raises(alpha):
    X, y = observations()
    with pytest.raises(ValueError):
        fit_ridge(X, y, alpha=alpha)


def test_bad_shapes_labels_indices_switches_and_feature_order_raise():
    X, y = observations()
    for call in [lambda: fit_ridge(X.to_numpy(), y), lambda: fit_ridge(X, list(y)),
                 lambda: predict_linear(X, None)]:
        with pytest.raises(TypeError):
            call()
    with pytest.raises(ValueError, match="identical indices"):
        fit_ridge(X, y.reset_index(drop=True))
    with pytest.raises(ValueError):
        fit_ridge(X, y, fit_intercept=1)
    with pytest.raises(ValueError):
        fit_ridge(X, y, missing="fill")
    duplicate = X.copy()
    duplicate.columns = ["a", "a"]
    with pytest.raises(ValueError, match="unique"):
        fit_ridge(duplicate, y)
    fitted = fit_ridge(X, y)
    with pytest.raises(ValueError, match="columns and order"):
        predict_linear(X[["b", "a"]], fitted)


@pytest.mark.parametrize("columns", [[1, 2], ["a", 2], [("asset", "a"), ("asset", "b")]])
def test_feature_identifiers_have_no_market_schema(columns):
    X, y = observations()
    X.columns = pd.Index(columns)
    fitted = fit_ridge(X, y)
    assert len(predict_linear(X, fitted)) == len(X)


def test_prediction_preserves_empty_index_and_returns_unbounded_target_units():
    X = pd.DataFrame({"a": [-1., 0., 1.]})
    y = pd.Series([-100., 0., 100.])
    fit = fit_ridge(X, y, alpha=0.)
    pred = predict_linear(pd.DataFrame({"a": [-2., 2.]}), fit)
    np.testing.assert_allclose(pred, [-200., 200.], rtol=0, atol=1e-12)
    empty = predict_linear(X.iloc[:0], fit)
    assert empty.empty and empty.dtype == np.dtype("float64") and empty.index.equals(X.index[:0])


def test_training_labels_are_bounded_before_missing_rows_are_filtered():
    index = pd.date_range("2025-01-01", periods=80, freq="h", tz="UTC")
    source = pd.Series(np.sin(np.arange(80)/7.) + np.arange(80)*.01, index=index)
    X = har_design(source, windows=(3, 8))
    horizon, train_stop = 5, 50
    target = source.shift(-horizon)
    label_time = pd.Series(index, index=index).shift(-horizon)
    train = (pd.Series(np.arange(len(index)), index=index) < train_stop) & (label_time <= index[train_stop-1])
    fitted = fit_ridge(X.loc[train], target.loc[train], missing="drop")
    assert label_time.loc[train].max() <= index[train_stop-1]
    changed = source.copy()
    changed.iloc[train_stop:] = 9999.
    changed_X = har_design(changed, windows=(3, 8))
    changed_target = changed.shift(-horizon)
    assert_frame_equal(X.loc[train], changed_X.loc[train], check_exact=True)
    assert fitted == fit_ridge(changed_X.loc[train], changed_target.loc[train], missing="drop")
    snapshot = fitted
    predict_linear(changed_X.iloc[train_stop:], fitted)
    assert fitted == snapshot


def test_one_solver_call_per_fit_and_no_fitting_during_prediction(monkeypatch):
    original = np.linalg.lstsq
    calls = []
    def counted(*args, **kwargs):
        calls.append(args[0].copy())
        return original(*args, **kwargs)
    monkeypatch.setattr(np.linalg, "lstsq", counted)
    X, y = observations()
    fitted = fit_ridge(X, y, alpha=4.)
    assert len(calls) == 1
    assert calls[0].shape == (6, 2)
    predict_linear(X, fitted)
    predict_linear(X, fitted)
    assert len(calls) == 1


def test_pure_fitting_and_prediction_need_no_io_environment_or_random_state(monkeypatch):
    X, y = observations()
    before = X.copy(deep=True), y.copy(deep=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected I/O, environment or randomness")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    for name in ["seed", "random", "default_rng"]:
        monkeypatch.setattr(np.random, name, forbidden)
    fit = fit_ridge(X, y)
    assert fit == fit_ridge(X, y)
    assert_series_equal(predict_linear(X, fit), predict_linear(X, fit), check_exact=True)
    assert_frame_equal(X, before[0], check_exact=True)
    assert_series_equal(y, before[1], check_exact=True)
