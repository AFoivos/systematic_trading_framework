"""Regression label units, future windows, explicit scales and legacy sign conventions."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal
from systematic_trading import targets

NAMES = ("volatility_normalized_return", "risk_adjusted_return", "r_multiple_return", "future_mfe", "future_mae", "mfe_mae_score", "downside_adjusted_return", "future_trend_slope", "future_path_efficiency", "excess_return", "residual_return", "future_range")


def call(name, values):
    calls = {
        "volatility_normalized_return": ((values * .01, values, values * .02), {}),
        "risk_adjusted_return": ((values * .01, values * .02), {}),
        "r_multiple_return": ((values * .01, values, values * .02), {}),
        "future_mfe": ((values, values + 1, values - 1), {"horizon": 2}),
        "future_mae": ((values, values + 1, values - 1), {"horizon": 2}),
        "mfe_mae_score": ((values * .01, values * -.02), {}),
        "downside_adjusted_return": ((values * .01, values * -.02), {}),
        "future_trend_slope": ((values,), {"horizon": 2}),
        "future_path_efficiency": ((values,), {"horizon": 2}),
        "excess_return": ((values * .01, values * .005), {}),
        "residual_return": ((values * .01, values * .005, values * 0 + 2), {}),
        "future_range": ((values, values + 1, values - 1), {"horizon": 2}),
    }
    args, kwargs = calls[name]
    return getattr(targets, name)(*args, **kwargs)


@pytest.mark.parametrize("name", NAMES)
def test_full_index_float64_unnamed_and_input_preservation(name):
    values = pd.Series(np.arange(1, 9, dtype=float), index=pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC"), name="source")
    before = values.copy(deep=True)
    result = call(name, values)
    assert result.index.equals(values.index)
    assert result.dtype == np.dtype("float64")
    assert result.name is None
    assert_series_equal(values, before)


@pytest.mark.parametrize("name", NAMES)
def test_empty_inputs_keep_index(name):
    values = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    result = call(name, values)
    assert result.empty and result.index.equals(values.index)


@pytest.mark.parametrize("direction", ["long", "short", "signed"])
def test_excursion_units_signs_and_ties(direction):
    price = pd.Series([100., 110., 100.])
    high = pd.Series([1000., 110., 120.])
    low = pd.Series([1., 90., 80.])
    assert targets.future_mfe(price, high, low, horizon=2, direction=direction).iloc[0] == pytest.approx(.2)
    assert targets.future_mae(price, high, low, horizon=2, direction=direction).iloc[0] == pytest.approx(-.2)


def test_short_excursions_use_entry_notional_without_reciprocal_price_returns():
    price = pd.Series([100., 2000.])
    high, low = pd.Series([100., 2100.]), pd.Series([100., 1900.])
    assert targets.future_mfe(price, high, low, horizon=1, direction="short").iloc[0] == -18.
    assert targets.future_mae(price, high, low, horizon=1, direction="short").iloc[0] == -20.


def test_mae_is_entry_relative_and_not_peak_to_trough_drawdown():
    prices = pd.Series([100., 150., 120.])
    high, low = prices.copy(), prices.copy()
    assert targets.future_mae(prices, high, low, horizon=2).iloc[0] == pytest.approx(.2)


@pytest.mark.parametrize("name", ["future_mfe", "future_mae", "future_range", "future_trend_slope", "future_path_efficiency"])
def test_future_labels_stop_at_declared_horizon_and_keep_missing_tail(name):
    values = pd.Series(np.arange(1, 21, dtype=float))
    changed = values.copy()
    changed.iloc[12:] *= 100
    original, modified = call(name, values), call(name, changed)
    assert_series_equal(original.iloc[:10], modified.iloc[:10], check_exact=True)
    assert original.iloc[-2:].isna().all()


def test_excursion_window_does_not_fill_internal_missing_bars():
    price = pd.Series([100., 110., 120., 130.])
    high, low = price + 1, price - 1
    high.iloc[1] = np.nan
    for fn in (targets.future_mfe, targets.future_mae, targets.future_range):
        result = fn(price, high, low, horizon=2)
        assert np.isnan(result.iloc[0])
        assert np.isfinite(result.iloc[1])


def test_path_slope_range_and_normalization_units():
    price = pd.Series([100., 110., 120.])
    assert targets.future_trend_slope(price, horizon=2).iloc[0] == pytest.approx(.1)
    assert targets.future_trend_slope(price, horizon=2, normalize_by_price=False).iloc[0] == 10.
    assert targets.future_range(price, price + 10, price - 10, horizon=2).iloc[0] == pytest.approx(.3)
    assert targets.future_range(price, price + 10, price - 10, horizon=2, normalize="none").iloc[0] == 30.
    assert targets.future_range(price, price + 10, price - 10, horizon=2, normalize="volatility", volatility=price * 0 + 2).iloc[0] == 15.
    path = pd.Series([100., 110., 90.])
    assert targets.future_path_efficiency(path, horizon=2).iloc[0] == pytest.approx(-1 / 3)
    assert targets.future_path_efficiency(path, horizon=2, signed=False).iloc[0] == pytest.approx(1 / 3)
    assert targets.future_path_efficiency(path * 0 + 100, horizon=2).isna().all()


def test_scaling_scores_and_benchmark_composition():
    future, prices, vol = pd.Series([.1]), pd.Series([100.]), pd.Series([2.])
    assert targets.volatility_normalized_return(future, prices, vol).iloc[0] == 5.
    assert targets.r_multiple_return(future, prices, vol).iloc[0] == 2.5
    assert targets.risk_adjusted_return(future, pd.Series([.02])).iloc[0] == 5.
    assert targets.mfe_mae_score(pd.Series([.2]), pd.Series([-.1])).iloc[0] == 2.
    assert targets.mfe_mae_score(pd.Series([.2]), pd.Series([-.1]), mode="difference").iloc[0] == pytest.approx(.1)
    assert targets.downside_adjusted_return(future, pd.Series([-.2]), penalty_lambda=2).iloc[0] == pytest.approx(-.3)
    assert targets.excess_return(future, pd.Series([.03])).iloc[0] == pytest.approx(.07)
    assert targets.residual_return(future, pd.Series([.03]), pd.Series([2.])).iloc[0] == pytest.approx(.04)


def test_small_scales_mask_instead_of_clipping_denominators():
    s = pd.Series([0., 1e-13, np.inf, -1., .1])
    result = targets.risk_adjusted_return(pd.Series([1.] * 5), s, floor=1e-12)
    np.testing.assert_allclose(result, [np.nan, np.nan, np.nan, np.nan, 10.], equal_nan=True)


@pytest.mark.parametrize("fn", [targets.future_trend_slope, targets.future_path_efficiency])
def test_two_step_estimands_require_at_least_two_future_observations(fn):
    with pytest.raises(ValueError, match="horizon"):
        fn(pd.Series([1., 2.]), horizon=1)


def test_beta_is_supplied_without_any_full_sample_calibration():
    future = pd.Series([.1, .2, .3])
    benchmark = pd.Series([.02, .03, .04])
    beta = pd.Series([2., 2., 2.])
    original = targets.residual_return(future, benchmark, beta)
    changed = future.copy()
    changed.iloc[-1] = 1000
    assert_series_equal(original.iloc[:2], targets.residual_return(changed, benchmark, beta).iloc[:2])


def test_public_inputs_validation_and_alignment():
    s = pd.Series([1., 2.])
    with pytest.raises(ValueError, match="indices"):
        targets.excess_return(s, s.rename(index={0: 10}))
    with pytest.raises(TypeError, match="Series"):
        targets.residual_return([1., 2.], s, s)
    with pytest.raises(ValueError, match="direction"):
        targets.future_mae(s, s, s, horizon=1, direction="invalid")
    with pytest.raises(ValueError, match="atr_multiple"):
        targets.r_multiple_return(s, s, s, atr_multiple=0)
    with pytest.raises(ValueError, match="penalty_lambda"):
        targets.downside_adjusted_return(s, s, penalty_lambda=-1)
    with pytest.raises(ValueError, match="floor"):
        targets.risk_adjusted_return(s, s, floor=0)
