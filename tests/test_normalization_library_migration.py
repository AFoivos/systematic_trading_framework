"""Normalization units, tie conventions, missing windows and temporal availability."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features

NAMES = ("atr_scaled_distance", "atr_fraction", "volatility_scaled_return", "range_position", "rolling_percent_rank", "robust_zscore", "relative_volume", "rolling_beta_residual")


def calculate(name, s):
    calls = {
        "atr_scaled_distance": ((s, s * .5, s * .1), {}),
        "atr_fraction": ((s * .1, s), {}),
        "volatility_scaled_return": ((s, s * .1), {}),
        "range_position": ((s, s + 1, s - 1), {"window": 3}),
        "rolling_percent_rank": ((s,), {"window": 3}),
        "robust_zscore": ((s,), {"window": 3}),
        "relative_volume": ((s,), {"window": 3, "include_zscore": True}),
        "rolling_beta_residual": ((s * 2 + .01, s), {"window": 3}),
    }
    args, kwargs = calls[name]
    return getattr(features, name)(*args, **kwargs)


@pytest.mark.parametrize("name", NAMES)
def test_prefix_causality_index_and_no_mutation(name):
    s = pd.Series(10 + np.sin(np.arange(32)) + np.arange(32) / 10, index=pd.date_range("2024-01-01", periods=32, freq="h", tz="UTC"))
    before = s.copy(deep=True)
    changed = s.copy()
    changed.iloc[20:] *= 100
    original, modified = calculate(name, s), calculate(name, changed)
    compare = assert_frame_equal if isinstance(original, pd.DataFrame) else assert_series_equal
    compare(original.iloc[:20], modified.iloc[:20], check_exact=True)
    assert original.index.equals(s.index)
    assert_series_equal(s, before)


@pytest.mark.parametrize("name", NAMES)
def test_empty_normalizations_keep_index(name):
    s = pd.Series([], index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    result = calculate(name, s)
    assert result.empty and result.index.equals(s.index)


def test_percent_rank_preserves_both_tie_conventions():
    s = pd.Series([1., 1., 2., 1.])
    prior = features.rolling_percent_rank(s, window=3)
    inclusive = features.rolling_percent_rank(s, window=3, shift_window=False)
    assert prior.iloc[:3].isna().all()
    assert prior.iloc[3] == pytest.approx(2 / 3)
    assert inclusive.iloc[3] == .5
    assert prior.dtype == np.dtype("float32")


def test_robust_score_uses_prior_median_and_mad():
    result = features.robust_zscore(pd.Series([1., 2., 3., 4.]), window=3, mad_scale=1.)
    np.testing.assert_allclose(result, [np.nan, np.nan, np.nan, 2.], equal_nan=True)
    assert features.robust_zscore(pd.Series([1.] * 6), window=3).isna().all()


def test_units_and_zero_scale_policies():
    s = pd.Series([10., 20.])
    atr = pd.Series([2., 0.])
    np.testing.assert_allclose(features.atr_scaled_distance(s, s * .5, atr), [2.5, np.nan], equal_nan=True)
    np.testing.assert_allclose(features.atr_fraction(atr, s), [.2, 0.])
    np.testing.assert_allclose(features.volatility_scaled_return(s, atr), [5., np.nan], equal_nan=True)
    assert features.atr_fraction(atr, s * 0).isna().all()


def test_relative_volume_statistics_exclude_current_value_by_default():
    s = pd.Series([1., 2., 3., 8.])
    result = features.relative_volume(s, window=3, include_zscore=True)
    assert result.relative_volume.iloc[3] == 4.
    assert result.zscore.iloc[3] == pytest.approx(6 / np.sqrt(2 / 3))
    assert list(features.relative_volume(s, window=3)) == ["relative_volume"]
    assert features.relative_volume(s * 0, window=3).isna().all().all()


def test_beta_residual_includes_intercept_and_preserves_prior_state():
    benchmark = pd.Series([.01, .03, -.02, .04, -.01, .02])
    asset = .01 + 2 * benchmark
    result = features.rolling_beta_residual(asset, benchmark, window=3)
    assert list(result) == ["residual", "beta", "alpha"]
    assert result.iloc[:3].isna().all().all()
    np.testing.assert_allclose(result.beta.iloc[3:], 2., rtol=1e-6)
    np.testing.assert_allclose(result.alpha.iloc[3:], .01, rtol=1e-6)
    np.testing.assert_allclose(result.residual.iloc[3:], 0., atol=1e-8)
    assert all(dtype == np.dtype("float32") for dtype in result.dtypes)


def test_range_position_and_flat_range():
    s = pd.Series([2., 3., 4.])
    assert features.range_position(s, s + 1, s - 1, window=2).iloc[-1] == pytest.approx(2 / 3)
    assert features.range_position(s, s, s, window=2).iloc[-1] == 1.
    assert features.range_position(s * 0, s * 0, s * 0, window=2).isna().all()


def test_alignment_and_window_validation():
    a = pd.Series([1., 2.])
    with pytest.raises(ValueError, match="indices"):
        features.atr_fraction(a, a.rename(index={0: 5}))
    with pytest.raises(ValueError, match="window"):
        features.rolling_percent_rank(a, window=1)
    with pytest.raises(ValueError, match="min_periods"):
        features.robust_zscore(a, window=2, min_periods=3)
