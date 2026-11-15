"""Hand-calculated geometry and pressure allocations, independent of adapters."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features
from systematic_trading.features import candles, normalizations, flow


def observations():
    return [pd.Series(values) for values in ([10.,12.], [15.,16.], [8.,9.], [13.,10.])]


def test_geometry_has_independent_frozen_raw_values_and_ratios():
    inputs = observations()
    originals = [value.copy(deep=True) for value in inputs]
    result = features.candle_geometry(*inputs)
    expected = pd.DataFrame({"range": [7.,7.], "body": [3.,-2.], "upper_wick": [2.,4.],
                             "lower_wick": [2.,1.], "body_ratio": [3./7.,2./7.],
                             "upper_wick_ratio": [2./7.,4./7.], "lower_wick_ratio": [2./7.,1./7.],
                             "close_location": [5./7.,1./7.], "pressure": [3./7.,-5./7.]})
    assert_frame_equal(result, expected, check_exact=False, rtol=1e-15, atol=1e-15)
    for value, original in zip(inputs, originals):assert_series_equal(value, original, check_exact=True)


def test_flat_negative_and_small_ranges_are_not_replaced_with_epsilon():
    values = pd.Series([10.])
    flat = features.candle_geometry(values, values, values, values)
    assert flat.iloc[0,:4].eq(0.).all()
    assert flat.iloc[0,4:].isna().all()
    negative = features.candle_geometry(values, values-1., values+1., values)
    assert negative.range.iloc[0] == -2.
    assert negative.iloc[0,4:].isna().all()
    small = features.candle_geometry(values, values+.5, values-.5, values, eps=1.)
    assert small.range.iloc[0] == 1.
    assert small.iloc[0,4:].isna().all()


def test_geometry_exposes_out_of_range_finite_values_without_clipping():
    open_, high, low, close = observations()
    close.iloc[0] = 20.
    result = features.candle_geometry(open_, high, low, close)
    assert result.upper_wick.iloc[0] == -5.
    assert result.close_location.iloc[0] > 1. and result.pressure.iloc[0] > 1.
    assert result.body_ratio.iloc[0] > 1.


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_body_endpoint_does_not_infer_a_wick_from_the_other_endpoint(bad):
    inputs = observations();inputs[0].iloc[0] = bad
    result = features.candle_geometry(*inputs)
    assert result.iloc[0][["body","upper_wick","lower_wick","body_ratio","upper_wick_ratio","lower_wick_ratio"]].isna().all()
    assert result.range.iloc[0] == 7.
    assert result.close_location.iloc[0] == 5./7.


def test_volume_proxy_allocations_have_independent_values_and_zero_policy():
    volume, pressure = pd.Series([100.,50.,0.]), pd.Series([-1.,.2,1.])
    before = [volume.copy(), pressure.copy()]
    result = features.volume_from_pressure(volume, pressure)
    expected = pd.DataFrame({"signed_volume_proxy": [-100.,10.,0.], "buy_volume_proxy": [0.,30.,0.],
                             "sell_volume_proxy": [100.,20.,0.], "normalized_flow_proxy": [-1.,.2,np.nan]})
    assert_frame_equal(result, expected, check_exact=True)
    np.testing.assert_array_equal(result.buy_volume_proxy+result.sell_volume_proxy, volume)
    for value, original in zip((volume, pressure), before):assert_series_equal(value, original, check_exact=True)
    small = features.volume_from_pressure(volume, pressure, eps=50.)
    assert small.normalized_flow_proxy.iloc[1:].isna().all()
    assert small.signed_volume_proxy.iloc[1] == 10.


@pytest.mark.parametrize("volume,pressure", [(-1.,0.), (np.nan,0.), (np.inf,0.), (1.,np.inf), (1.,np.nan), (1.,-1.01), (1.,1.01)])
def test_proxy_inputs_outside_its_mathematical_domain_are_missing(volume, pressure):
    result = features.volume_from_pressure(pd.Series([volume]), pd.Series([pressure]))
    assert result.iloc[0].isna().all()


@pytest.mark.parametrize("name", ["candle_geometry", "volume_from_pressure"])
@pytest.mark.parametrize("eps", [-1., np.nan, np.inf, True, "0"])
def test_epsilon_domain(name, eps):
    values = [pd.Series([1.])]*(4 if name == "candle_geometry" else 2)
    with pytest.raises(ValueError, match="eps"):getattr(features,name)(*values, eps=eps)


@pytest.mark.parametrize("name", ["candle_geometry", "volume_from_pressure"])
def test_empty_results_and_index_agreement(name):
    empty = pd.Series(dtype="float32", index=pd.DatetimeIndex([], tz="UTC"))
    values = [empty]*(4 if name == "candle_geometry" else 2)
    result = getattr(features,name)(*values)
    assert result.empty and len(result.columns) == (9 if name == "candle_geometry" else 4)
    assert result.index.equals(empty.index)
    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)
    values = [pd.Series([1.,2.])]*len(values)
    with pytest.raises(TypeError, match="Series"):getattr(features,name)([1.,2.], *values[1:])
    values[-1] = values[-1].iloc[::-1]
    with pytest.raises(ValueError, match="indices"):getattr(features,name)(*values)


def test_geometry_reuses_raw_span_and_location_for_combined_outputs(monkeypatch):
    original = normalizations._range_span
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(normalizations, "_range_span", counted)
    monkeypatch.setattr(candles, "_range_span", counted)
    result = features.candle_geometry(*observations())
    assert calls == [1]
    np.testing.assert_array_equal(result.pressure, 2*result.close_location-1)


def test_pressure_allocations_and_normalization_have_one_shared_owner(monkeypatch):
    calls = {"signed":0, "normalized":0}
    original_signed, original_flow = flow._signed_volume_values, flow._flow_imbalance_values
    def signed(*args, **kwargs):
        calls["signed"] += 1
        return original_signed(*args, **kwargs)
    def normalized(*args, **kwargs):
        calls["normalized"] += 1
        return original_flow(*args, **kwargs)
    monkeypatch.setattr(flow, "_signed_volume_values", signed)
    monkeypatch.setattr(flow, "_flow_imbalance_values", normalized)
    features.volume_from_pressure(pd.Series([100.,50.]), pd.Series([.5,-.5]))
    assert calls == {"signed":1, "normalized":1}


def test_range_fraction_default_convention_and_supplied_intermediates_match():
    values, high, low = pd.Series([3.,4.]), pd.Series([5.,7.]), pd.Series([1.,1.])
    expected = pd.Series([50.,50.])
    assert_series_equal(normalizations._range_fraction(values,high,low,scale=100.), expected)
    assert_series_equal(normalizations._range_fraction(values,high,low,scale=100.,span=pd.Series([4.,6.]),offset=pd.Series([2.,3.])), expected)
