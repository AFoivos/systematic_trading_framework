"""Independent flow arithmetic, temporal contracts and volume-bucket regressions."""
from __future__ import annotations

import builtins
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from systematic_trading import features
from systematic_trading.features import flow


def quotes():
    index = pd.date_range("2025-01-01", periods=5, freq="h", tz="UTC").as_unit("s")
    return tuple(pd.Series(values, index=index) for values in [
        [10., 10., 11., 10., 10.], [12., 12., 13., 12., 12.],
        [5., 7., 8., 6., 4.], [9., 10., 11., 7., 3.],
    ])


def test_trade_components_have_independent_frozen_values_and_preserve_inputs():
    buy = pd.Series([8., 3., 0., np.nan], name="buy")
    sell = pd.Series([2., 7., 0., 1.], name="sell")
    before = [buy.copy(), sell.copy()]
    result = features.trade_flow_components(buy, sell)
    assert_frame_equal(result, pd.DataFrame({"signed_flow": [6., -4., 0., np.nan],
                                            "total_flow": [10., 10., 0., np.nan]}))
    for actual, expected in zip((buy, sell), before):
        assert_series_equal(actual, expected, check_exact=True)


def test_book_flow_equal_up_and_down_quote_rules_have_frozen_values():
    result = features.book_flow_components(*quotes())
    expected = pd.DataFrame({"signed_flow": [np.nan, 1., 18., -15., 2.],
                             "total_flow": [14., 17., 19., 13., 7.]}, index=quotes()[0].index)
    assert_frame_equal(result, expected, check_exact=True)


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("field", range(4))
def test_public_book_flow_missing_inputs_invalidate_current_and_following_row(missing, field):
    inputs = [value.copy() for value in quotes()]
    inputs[field].iloc[2] = missing
    result = features.book_flow_components(*inputs)
    assert result.signed_flow.iloc[[0, 2, 3]].isna().all()
    assert result.signed_flow.iloc[1] == 1.
    assert result.signed_flow.iloc[4] == 2.
    if field >= 2:
        assert pd.isna(result.total_flow.iloc[2])
    else:
        assert result.total_flow.iloc[2] == 19.


def test_trailing_flow_and_bar_vpin_use_distinct_signed_numerators():
    signed = pd.Series([4., -2., 6., -4.])
    total = pd.Series([10., 10., 20., 10.])
    np.testing.assert_allclose(features.rolling_flow_imbalance(signed, window=2), [np.nan, 2., 4., 2.])
    np.testing.assert_allclose(features.rolling_flow_imbalance(signed, total, window=2, normalize=True),
                               [np.nan, .1, 4./30., 2./30.])
    np.testing.assert_allclose(features.vpin(signed, total, window=2), [np.nan, .3, 8./30., 10./30.])


def test_zero_denominators_and_inconsistent_inputs_are_not_repaired_or_clipped():
    signed, total = pd.Series([4., 4.]), pd.Series([1., 1.])
    assert features.vpin(signed, total, window=2).iloc[-1] == 4.
    assert features.vpin(signed, total, window=1, bucket_volume=1.).eq(4.).all()
    assert features.rolling_flow_imbalance(signed, total, normalize=True).eq(4.).all()
    assert features.vpin(signed, total*0., window=1).isna().all()
    assert features.rolling_flow_imbalance(signed, total*0., normalize=True).isna().all()


def test_one_row_aggregation_retains_distinct_infinity_conventions():
    signed, total = pd.Series([1., np.inf, 3.]), pd.Series([2., 2., 2.])
    assert np.isinf(features.rolling_flow_imbalance(signed).iloc[1])
    assert np.isinf(features.rolling_flow_imbalance(signed, total, normalize=True).iloc[1])
    assert pd.isna(features.vpin(signed, total, window=1).iloc[1])
    assert features.vpin(signed, total, window=1).iloc[2] == 1.5


def test_bucket_completion_partial_carry_and_multiple_buckets_have_frozen_values():
    signed = pd.Series([4., -2., 6., -4., 0.])
    total = pd.Series([5., 5., 10., 5., 5.])
    np.testing.assert_allclose(features.vpin(signed, total, window=2, bucket_volume=10.),
                               [np.nan, np.nan, .4, .4, .5])
    assert features.vpin(pd.Series([10.]), pd.Series([25.]), window=2, bucket_volume=10.).iloc[0] == .4


def test_missing_negative_and_zero_volume_rows_keep_bucket_state_and_output():
    signed = pd.Series([4., np.nan, 0., -9., -2., np.nan, 2., 6.])
    total = pd.Series([5., 10., 0., -1., 5., 10., np.inf, 10.])
    result = features.vpin(signed, total, window=1, bucket_volume=10.)
    np.testing.assert_allclose(result, [np.nan, np.nan, np.nan, np.nan, .2, .2, .2, .6])


@pytest.mark.parametrize("bucket", [0., -1., np.nan, np.inf, -np.inf, True, "10"])
def test_bucket_size_must_be_finite_positive_numeric(bucket):
    with pytest.raises(ValueError, match="bucket_volume"):
        features.vpin(pd.Series([1.]), pd.Series([1.]), window=1, bucket_volume=bucket)


def test_bucket_numerical_stagnation_raises_instead_of_hanging():
    script = '''
import pandas as pd
from systematic_trading.features import vpin
try:
    vpin(pd.Series([1.]), pd.Series([1.]), window=1, bucket_volume=1e-20)
except ValueError as exc:
    assert "numerical progress" in str(exc)
else:
    raise AssertionError("Missing bucket-loop progress guard")
'''
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["rolling_flow_imbalance", "vpin"])
@pytest.mark.parametrize("window", [0, -1, True, 1.5])
def test_invalid_observation_windows(name, window):
    values = pd.Series([1., 2.])
    with pytest.raises(ValueError, match="window"):
        getattr(features, name)(values, values, window=window)


def test_flow_normalization_requires_explicit_total_and_boolean_choice():
    values = pd.Series([1., 2.])
    with pytest.raises(ValueError, match="total_flow"):
        features.rolling_flow_imbalance(values, normalize=True)
    with pytest.raises(ValueError, match="normalize"):
        features.rolling_flow_imbalance(values, values, normalize=1)


@pytest.mark.parametrize("name", ["trade_flow_components", "book_flow_components", "rolling_flow_imbalance", "vpin"])
def test_local_series_and_index_contracts(name):
    values = pd.Series([1., 2., 3.])
    inputs = [values]*4 if name == "book_flow_components" else [values]*2
    with pytest.raises(TypeError, match="Series"):
        getattr(features, name)(values.to_numpy(), *inputs[1:])
    inputs[-1] = values.iloc[::-1]
    with pytest.raises(ValueError, match="indices"):
        getattr(features, name)(*inputs)


def test_empty_outputs_keep_float64_schema_and_duplicate_index_order():
    empty = pd.Series(dtype="float32", index=pd.DatetimeIndex([], tz="UTC"))
    for result in [features.trade_flow_components(empty, empty), features.book_flow_components(empty, empty, empty, empty)]:
        assert result.empty and list(result) == ["signed_flow", "total_flow"]
        assert result.index.equals(empty.index)
        assert all(dtype == np.dtype("float64") for dtype in result.dtypes)
    for result in [features.vpin(empty, empty), features.vpin(empty, empty, bucket_volume=10.),
                   features.rolling_flow_imbalance(empty)]:
        assert result.empty and result.dtype == np.dtype("float64") and result.index.equals(empty.index)
    inputs = [value.set_axis([2, 2, 0, 0, 1]) for value in quotes()]
    assert features.book_flow_components(*inputs).index.tolist() == [2, 2, 0, 0, 1]


def test_precomputed_trade_components_are_reused_and_bar_vpin_calls_shared_aggregation(monkeypatch):
    original_trade, original_aggregation = flow._trade_flow_values, flow._flow_imbalance_values
    trade_calls, aggregation_calls = [], []
    def counted_trade(*args, **kwargs):
        trade_calls.append(1)
        return original_trade(*args, **kwargs)
    def counted_aggregation(*args, **kwargs):
        aggregation_calls.append(kwargs)
        return original_aggregation(*args, **kwargs)
    monkeypatch.setattr(flow, "_trade_flow_values", counted_trade)
    monkeypatch.setattr(flow, "_flow_imbalance_values", counted_aggregation)
    components = features.trade_flow_components(pd.Series([8., 3., 4.]), pd.Series([2., 7., 6.]))
    features.rolling_flow_imbalance(components.signed_flow, components.total_flow, window=2, normalize=True)
    result = features.vpin(components.signed_flow, components.total_flow, window=2)
    assert trade_calls == [1]
    assert len(aggregation_calls) == 2 and aggregation_calls[-1]["always_roll"] is True
    np.testing.assert_allclose(result, [np.nan, .5, .3])


@pytest.mark.parametrize("bucket", [None, 10.])
def test_vpin_modes_preserve_caller_data_and_future_prefix(bucket, monkeypatch):
    signed = pd.Series([4., -2., 6., -4., 0., 1.])
    total = pd.Series([5., 5., 10., 5., 5., 10.])
    before = [signed.copy(), total.copy()]
    result = features.vpin(signed, total, window=2, bucket_volume=bucket)
    assert_series_equal(result.iloc[:4], features.vpin(signed.iloc[:4], total.iloc[:4], window=2, bucket_volume=bucket), check_exact=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("Bucket calculation attempted I/O or hidden randomness")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    assert_series_equal(result, features.vpin(signed, total, window=2, bucket_volume=bucket), check_exact=True)
    for actual, expected in zip((signed, total), before):
        assert_series_equal(actual, expected, check_exact=True)


def test_book_previous_observations_are_shifted_once_and_reused(monkeypatch):
    original = pd.Series.shift
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(pd.Series, "shift", counted)
    result = features.book_flow_components(*quotes())
    assert len(calls) == 4
    assert result.signed_flow.iloc[-1] == 2.


def test_tiny_input_cannot_silently_fail_to_advance_a_partial_bucket():
    with pytest.raises(ValueError, match="numerical progress"):
        features.vpin(pd.Series([0., 0.]), pd.Series([.5, 1e-20]), window=1, bucket_volume=1.)
