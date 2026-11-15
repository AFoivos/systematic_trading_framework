"""Independent trailing second-moment, bipower and jump-variation contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features
from systematic_trading.features import variation


def test_semivariance_uses_the_full_window_not_sign_conditioned_counts():
    result = features.realized_semivariance(pd.Series([1.,-2.,3.,-4.]), window=2)
    np.testing.assert_allclose(result.positive, [np.nan,.5,4.5,4.5], equal_nan=True)
    np.testing.assert_allclose(result.negative, [np.nan,2.,2.,8.], equal_nan=True)
    np.testing.assert_allclose(result.imbalance, [np.nan,-.6,2.5/6.5,-3.5/12.5], equal_nan=True)


def test_variation_has_independent_values_and_an_extra_bipower_observation():
    result = features.realized_variation_components(pd.Series([1.,2.,3.,4.]), window=2)
    np.testing.assert_allclose(result.realized_variance, [np.nan,5.,13.,25.], equal_nan=True)
    np.testing.assert_allclose(result.realized_volatility, [np.nan,np.sqrt(5.),np.sqrt(13.),5.], equal_nan=True)
    np.testing.assert_allclose(result.bipower_variation, [np.nan,np.nan,4*np.pi,9*np.pi], equal_nan=True)
    np.testing.assert_allclose(result.jump_variation, [np.nan,np.nan,13-4*np.pi,0.], equal_nan=True)
    np.testing.assert_allclose(result.jump_share, [np.nan,np.nan,(13-4*np.pi)/13,0.], equal_nan=True)
    assert result.realized_volatility.iloc[1] != np.std([1.,2.])
    assert result.realized_volatility.iloc[1] != np.sqrt(np.mean(np.square([1.,2.])))


def test_zero_energy_and_explicit_epsilon_have_distinct_denominator_policies():
    values = pd.Series([0.]*4)
    assert features.realized_semivariance(values, window=2).imbalance.isna().all()
    assert features.realized_semivariance(values, window=2, eps=1.).imbalance.iloc[1:].eq(0.).all()
    assert features.realized_variation_components(values, window=2).jump_share.isna().all()
    assert features.realized_variation_components(values, window=2, eps=1.).jump_share.iloc[2:].eq(0.).all()


@pytest.mark.parametrize("bad", [np.nan,np.inf,-np.inf])
def test_missing_returns_invalidate_complete_windows_without_changing_the_grid(bad):
    values = pd.Series([1.,bad,2.,3.,4.])
    semi = features.realized_semivariance(values, window=2)
    assert semi.iloc[:3].isna().all().all()
    assert semi.positive.iloc[3] == 6.5 and semi.negative.iloc[3] == 0.
    components = features.realized_variation_components(values, window=2)
    assert components.realized_variance.iloc[:3].isna().all()
    assert components.realized_variance.iloc[3] == 13.
    assert pd.isna(components.bipower_variation.iloc[3])
    assert components.bipower_variation.iloc[4] == 9*np.pi
    assert len(components) == len(values)


def test_supplied_squared_and_absolute_inputs_are_reused_without_recomputation(monkeypatch):
    values = pd.Series([1.,-2.,3.,-4.])
    squared, absolute = values.pow(2), values.abs()
    before = [item.copy() for item in (values,squared,absolute)]
    expected = features.realized_variation_components(values, window=2)
    expected_semi = features.realized_semivariance(values, window=2)
    def forbidden(*args, **kwargs):raise AssertionError("Supplied intermediate recomputed")
    monkeypatch.setattr(variation, "_squared_return_values", forbidden)
    monkeypatch.setattr(pd.Series, "abs", forbidden)
    actual = features.realized_variation_components(values, window=2, squared_returns=squared, absolute_returns=absolute)
    assert_frame_equal(actual, expected, check_exact=True)
    assert_frame_equal(features.realized_semivariance(values, window=2, squared_returns=squared), expected_semi, check_exact=True)
    for item, original in zip((values,squared,absolute),before):assert_series_equal(item,original,check_exact=True)


def test_combined_variation_calculates_the_realized_variance_once(monkeypatch):
    original = variation._realized_variance_values;calls=[]
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(variation, "_realized_variance_values", counted)
    result = features.realized_variation_components(pd.Series([1.,2.,3.,4.]), window=2)
    assert calls == [1]
    np.testing.assert_array_equal(result.realized_volatility, np.sqrt(result.realized_variance))


@pytest.mark.parametrize("name", ["realized_semivariance","realized_variation_components"])
@pytest.mark.parametrize("window", [0,-1,True,1.5])
def test_invalid_window(name,window):
    with pytest.raises(ValueError,match="window"):getattr(features,name)(pd.Series([1.,2.]),window=window)


@pytest.mark.parametrize("name", ["realized_semivariance","realized_variation_components"])
@pytest.mark.parametrize("eps", [-1.,np.nan,np.inf,True])
def test_invalid_epsilon(name,eps):
    with pytest.raises(ValueError,match="eps"):getattr(features,name)(pd.Series([1.,2.]),window=2,eps=eps)


@pytest.mark.parametrize("name", ["realized_semivariance","realized_variation_components"])
def test_empty_schema_local_type_index_and_supplied_input_checks(name):
    empty = pd.Series(dtype="float32",index=pd.DatetimeIndex([],tz="UTC"))
    result=getattr(features,name)(empty,window=2)
    assert result.empty and len(result.columns)==(3 if name=="realized_semivariance" else 5)
    assert result.index.equals(empty.index)
    assert all(dtype==np.dtype("float64") for dtype in result.dtypes)
    with pytest.raises(TypeError,match="Series"):getattr(features,name)([1.,2.],window=2)
    values=pd.Series([1.,2.])
    with pytest.raises(ValueError,match="indices"):
        getattr(features,name)(values,window=2,squared_returns=values.iloc[::-1])
    unavailable=getattr(features,name)(values,window=2,squared_returns=pd.Series([-1.,np.inf]))
    column="positive" if name=="realized_semivariance" else "realized_variance"
    assert unavailable[column].isna().all()
