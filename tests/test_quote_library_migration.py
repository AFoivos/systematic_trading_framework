"""Independent pointwise quote values, units, references and reuse contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features
from systematic_trading.features import quotes


def test_midpoint_and_spread_units_have_independent_values():
    bid, ask = pd.Series([100., 101.]), pd.Series([100.1, 100.9])
    result = features.quote_metrics(bid, ask)
    np.testing.assert_allclose(result.mid, [100.05, 100.95], rtol=0., atol=1e-13)
    np.testing.assert_allclose(result.spread_absolute, [.1, -.1], rtol=0., atol=1e-13)
    np.testing.assert_allclose(result.spread_fraction, [.1/100.05, -.1/100.95], rtol=1e-12)
    np.testing.assert_allclose(result.spread_bps, [1000./100.05, -1000./100.95], rtol=1e-12)
    assert_series_equal(result.mid, features.quote_midpoint(bid, ask), check_exact=True)


def test_supplied_mid_is_used_without_recomputing_or_imposing_canonical_geometry(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Supplied midpoint was recomputed")
    monkeypatch.setattr(quotes, "_midpoint_values", forbidden)
    result = features.quote_metrics(pd.Series([2., -3.]), pd.Series([1., -1.]), mid=pd.Series([4., -2.]))
    np.testing.assert_array_equal(result.mid, [4., -2.])
    np.testing.assert_array_equal(result.spread_absolute, [-1., 2.])
    np.testing.assert_array_equal(result.spread_fraction, [-.25, -1.])


def test_zero_small_and_nonfinite_reference_only_invalidates_dependent_outputs():
    result = features.quote_metrics(pd.Series([1.]*5), pd.Series([2.]*5),
                                     mid=pd.Series([0., .1, -.1, 2., np.inf]), eps=.1)
    assert result.spread_absolute.eq(1.).all()
    assert result.spread_fraction.iloc[[0, 1, 2, 4]].isna().all()
    assert result.spread_bps.iloc[3] == 5000.
    assert pd.isna(result.mid.iloc[4])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_quote_inputs_remain_unavailable_without_filling(bad):
    bid, ask = pd.Series([1., bad, 3.]), pd.Series([2., 3., 4.])
    result = features.quote_metrics(bid, ask)
    assert result.iloc[1].isna().all()
    supplied = features.quote_metrics(bid, ask, mid=pd.Series([2., 2., 4.]))
    assert supplied.mid.iloc[1] == 2.
    assert supplied.iloc[1].drop(labels="mid").isna().all()
    assert result.mid.iloc[2] == 3.5


def test_finite_overflow_is_missing_without_repairing_inputs():
    values = pd.Series([1e308])
    assert pd.isna(features.quote_midpoint(values, values).iloc[0])
    assert pd.isna(features.quote_metrics(values*-1., values).spread_absolute.iloc[0])


@pytest.mark.parametrize("name", ["quote_midpoint", "quote_metrics"])
def test_quote_inputs_keep_order_dtype_names_and_full_precision(name):
    index = pd.Index([2, 0, 0, 1], name="observation")
    bid = pd.Series([1., 2., np.nan, 4.], index=index, name="bid", dtype="float32")
    ask = bid + .25
    before = [bid.copy(), ask.copy()]
    result = getattr(features, name)(bid, ask)
    assert result.index.equals(index)
    assert result.dtype == np.dtype("float64") if isinstance(result, pd.Series) else all(dtype == np.dtype("float64") for dtype in result.dtypes)
    for value, original in zip((bid, ask), before):
        assert_series_equal(value, original, check_exact=True)
    prefix = getattr(features, name)(bid.iloc[:2], ask.iloc[:2])
    if isinstance(result, pd.Series):assert_series_equal(result.iloc[:2], prefix, check_exact=True)
    else:assert_frame_equal(result.iloc[:2], prefix, check_exact=True)


def test_empty_quote_results_have_stable_float64_schema():
    values = pd.Series(dtype="float32", index=pd.DatetimeIndex([], tz="UTC"))
    midpoint = features.quote_midpoint(values, values)
    assert midpoint.empty and midpoint.dtype == np.dtype("float64")
    result = features.quote_metrics(values, values)
    assert result.empty and list(result) == ["mid", "spread_absolute", "spread_fraction", "spread_bps"]
    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)
    assert result.index.equals(values.index)


@pytest.mark.parametrize("eps", [-1., np.nan, np.inf, True, "0"])
def test_quote_epsilon_domain(eps):
    with pytest.raises(ValueError, match="eps"):
        features.quote_metrics(pd.Series([1.]), pd.Series([2.]), eps=eps)


def test_quote_series_and_index_checks_are_local():
    values = pd.Series([1., 2.])
    for function in [features.quote_midpoint, features.quote_metrics]:
        with pytest.raises(TypeError, match="Series"):function([1., 2.], values)
        with pytest.raises(ValueError, match="indices"):function(values, values.iloc[::-1])
    with pytest.raises(ValueError, match="indices"):
        features.quote_metrics(values, values, mid=values.iloc[::-1])


def test_combined_quote_metrics_calculate_midpoint_and_fraction_once(monkeypatch):
    counts = {"mid": 0, "fraction": 0}
    original_mid, original_fraction = quotes._midpoint_values, quotes._spread_fraction_values
    def midpoint(*args, **kwargs):
        counts["mid"] += 1
        return original_mid(*args, **kwargs)
    def fraction(*args, **kwargs):
        counts["fraction"] += 1
        return original_fraction(*args, **kwargs)
    monkeypatch.setattr(quotes, "_midpoint_values", midpoint)
    monkeypatch.setattr(quotes, "_spread_fraction_values", fraction)
    result = features.quote_metrics(pd.Series([1., 2.]), pd.Series([2., 3.]))
    assert counts == {"mid": 1, "fraction": 1}
    np.testing.assert_array_equal(result.spread_bps, result.spread_fraction*10000.)
