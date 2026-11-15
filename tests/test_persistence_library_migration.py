"""Independent variance ratio, local regression and exact/approximate half-life checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal,assert_series_equal
from systematic_trading import features
from systematic_trading.features import statistics,normalizations


def test_variance_ratio_components_have_independent_sample_and_population_values():
    one=pd.Series([1.,2.,3.,4.]);horizon=one*2.
    result=features.variance_ratio_components(one,horizon,window=3,horizon=2)
    np.testing.assert_allclose(result.one_period_variance,[np.nan,np.nan,1.,1.],equal_nan=True)
    np.testing.assert_allclose(result.horizon_variance,[np.nan,np.nan,4.,4.],equal_nan=True)
    np.testing.assert_allclose(result.variance_ratio,[np.nan,np.nan,2.,2.],equal_nan=True)
    population=features.variance_ratio_components(one,horizon,window=3,horizon=2,ddof=0)
    np.testing.assert_allclose(population.one_period_variance.iloc[2:],2./3.)
    np.testing.assert_allclose(population.variance_ratio.iloc[2:],2.)
    masked=features.variance_ratio_components(one,horizon,window=3,horizon=2,eps=1.)
    assert masked.variance_ratio.isna().all() and masked.one_period_variance.iloc[-1]==1.


def test_half_life_distinguishes_exact_ar1_from_euler_and_has_no_implicit_cap():
    values=pd.Series([0.,1.,1.5,1.75,1.875,1.9375,1.96875,1.984375])
    exact=features.rolling_mean_reversion(values,window=3)
    assert exact.iloc[:3].isna().all().all()
    np.testing.assert_allclose(exact.alpha.iloc[3:],1.,rtol=0.,atol=1e-12)
    np.testing.assert_allclose(exact.beta.iloc[3:],-.5,rtol=0.,atol=1e-12)
    np.testing.assert_allclose(exact.phi.iloc[3:],.5,rtol=0.,atol=1e-12)
    np.testing.assert_allclose(exact.half_life.iloc[3:],1.,rtol=0.,atol=1e-12)
    euler=features.rolling_mean_reversion(values,window=3,half_life_method="euler")
    np.testing.assert_allclose(euler.half_life.iloc[3:],2*np.log(2.),rtol=0.,atol=1e-12)
    capped=features.rolling_mean_reversion(values,window=3,max_half_life=.5)
    assert capped.half_life.iloc[3:].eq(.5).all()
    assert (exact.half_life.iloc[3:]>.5).all()


def test_unstable_oscillating_constant_and_missing_windows_do_not_claim_ar1_half_life():
    for values in [pd.Series([2.**i for i in range(8)]),pd.Series([(-.5)**i for i in range(8)]),pd.Series([1.]*8)]:
        assert features.rolling_mean_reversion(values,window=3).half_life.isna().all()
    values=pd.Series([0.,1.,1.5,np.nan,1.875,1.9375,1.96875,1.984375])
    result=features.rolling_mean_reversion(values,window=3)
    assert result.iloc[:7].isna().all().all()
    assert result.half_life.iloc[7]==pytest.approx(1.)


def test_trend_correlation_uses_explicit_positions_and_preserves_constants():
    values=pd.Series([5.,4.,3.,2.,1.])
    np.testing.assert_allclose(features.rolling_trend_correlation(values,window=3),[np.nan,np.nan,-1.,-1.,-1.],atol=1e-14,equal_nan=True)
    result=features.rolling_trend_correlation(values,window=3,positions=values)
    np.testing.assert_allclose(result.iloc[2:],1.,atol=1e-14)
    assert features.rolling_trend_correlation(values,window=3,positions=values*0.).isna().all()


def test_mean_reversion_uses_one_existing_fit_owner(monkeypatch):
    original=statistics._beta_parameters;calls=[]
    def counted(*args,**kwargs):
        calls.append(kwargs)
        return original(*args,**kwargs)
    monkeypatch.setattr(statistics,"_beta_parameters",counted)
    features.rolling_mean_reversion(pd.Series([0.,1.,1.5,1.75,1.875]),window=3)
    assert len(calls)==1 and calls[0]["compute_intercept"] is True


def test_beta_only_computation_skips_means_without_changing_beta(monkeypatch):
    x=pd.Series([0.,1.,1.5,1.75,1.875]);y=x.diff();x=x.shift(1)
    kwargs=dict(window=3,min_periods=3,shift_stats=False,eps=0.)
    expected,_=normalizations._beta_parameters(y,x,**kwargs)
    original=normalizations._kernels.rolling_values;calls=[]
    def counted(*args,**kwargs):
        calls.append(kwargs["statistic"])
        return original(*args,**kwargs)
    monkeypatch.setattr(normalizations._kernels,"rolling_values",counted)
    actual,intercept=normalizations._beta_parameters(y,x,**kwargs,compute_intercept=False)
    assert_series_equal(actual,expected,check_exact=True)
    assert intercept is None and calls==["cov","var"]


def test_full_precision_autocorrelation_is_shared_without_changing_old_float32_boundary():
    source=pd.Series([1.,3.,2.,6.,4.,7.,5.],name="returns")
    raw=statistics._autocorrelation_values(source,window=3,lag=1,min_periods=3)
    actual=features.rolling_autocorrelation(source,window=3,lag=1)
    assert_series_equal(actual,raw.astype("float32"),check_exact=True)
    assert raw.dtype==np.dtype("float64")


@pytest.mark.parametrize("name",["variance_ratio_components","rolling_mean_reversion","rolling_trend_correlation"])
@pytest.mark.parametrize("window",[0,1,True,2.5])
def test_invalid_window(name,window):
    values=pd.Series([1.,2.,3.]);args=(values,values) if name=="variance_ratio_components" else (values,)
    kwargs={"horizon":2} if name=="variance_ratio_components" else {}
    with pytest.raises(ValueError,match="window"):getattr(features,name)(*args,window=window,**kwargs)


@pytest.mark.parametrize("kwargs",[{"horizon":0},{"horizon":True},{"horizon":2,"ddof":-1},{"horizon":2,"ddof":3},{"horizon":2,"ddof":True}])
def test_variance_parameter_domain(kwargs):
    values=pd.Series([1.,2.,3.])
    with pytest.raises(ValueError):features.variance_ratio_components(values,values,window=3,**kwargs)


@pytest.mark.parametrize("kwargs",[{"half_life_method":"unknown"},{"max_half_life":0.},{"max_half_life":np.inf},{"max_half_life":True},{"eps":-1.},{"eps":np.nan}])
def test_mean_reversion_parameter_domain(kwargs):
    with pytest.raises(ValueError):features.rolling_mean_reversion(pd.Series([1.,2.,3.]),window=3,**kwargs)


@pytest.mark.parametrize("name",["variance_ratio_components","rolling_mean_reversion","rolling_trend_correlation"])
def test_empty_schema_local_inputs_and_nonmutation(name):
    empty=pd.Series(dtype="float32",index=pd.DatetimeIndex([],tz="UTC"))
    args=(empty,empty) if name=="variance_ratio_components" else (empty,)
    kwargs={"horizon":2} if name=="variance_ratio_components" else {}
    result=getattr(features,name)(*args,window=3,**kwargs)
    assert result.empty and result.index.equals(empty.index)
    if isinstance(result,pd.DataFrame):assert all(dtype==np.dtype("float64") for dtype in result.dtypes)
    else:assert result.dtype==np.dtype("float64")
    values=pd.Series([1.,2.,3.,4.,5.],index=[2,2,0,0,1],dtype="float32");before=values.copy()
    args=(values,values) if name=="variance_ratio_components" else (values,)
    output=getattr(features,name)(*args,window=3,**kwargs)
    assert output.index.equals(values.index)
    assert_series_equal(values,before,check_exact=True)
    if name=="variance_ratio_components":
        with pytest.raises(ValueError,match="indices"):getattr(features,name)(values,values.iloc[::-1],window=3,**kwargs)
    if name=="rolling_trend_correlation":
        with pytest.raises(ValueError,match="indices"):getattr(features,name)(values,window=3,positions=values.iloc[::-1])
