"""Independent numeric examples and causality contracts for rolling features."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal
from systematic_trading import features

NAMES = ("rolling_mean", "rolling_sum", "rolling_std", "rolling_zscore", "rolling_clip", "rolling_linear_regression", "rms", "slope")


def calculate(name, values):
    kwargs = {"window": 3}
    if name == "rolling_clip":
        kwargs.update(lower_q=.25, upper_q=.75)
    return getattr(features, name)(values, **kwargs)


@pytest.mark.parametrize("name", NAMES)
def test_index_dtype_input_preservation_and_future_prefix(name):
    values = pd.Series(np.sin(np.arange(32)) + np.arange(32), index=pd.date_range("2024-01-01", periods=32, freq="h", tz="UTC"), name="source")
    before = values.copy(deep=True)
    changed = values.copy()
    changed.iloc[20:] *= 100
    original, modified = calculate(name, values), calculate(name, changed)
    outputs = original if isinstance(original, tuple) else (original,)
    modified = modified if isinstance(modified, tuple) else (modified,)
    for output, other in zip(outputs, modified):
        assert output.index.equals(values.index)
        assert output.dtype == np.dtype("float32")
        assert_series_equal(output.iloc[:20], other.iloc[:20], check_exact=True)
    assert_series_equal(values, before)


@pytest.mark.parametrize("name", NAMES)
def test_empty_inputs_and_invalid_windows(name):
    values = pd.Series(dtype=float)
    result = calculate(name, values)
    for output in result if isinstance(result, tuple) else (result,):
        assert output.empty
        assert output.index.equals(values.index)
    with pytest.raises(ValueError, match="window"):
        getattr(features, name)(values, window=0)


@pytest.mark.parametrize("name,expected", [
    ("rolling_mean", [np.nan, 2., 4., 6.]),
    ("rolling_sum", [np.nan, 4., 8., 12.]),
    ("rolling_std", [np.nan, 1., 1., 1.]),
    ("rolling_zscore", [np.nan, np.nan, 3., 3.]),
    ("rms", [np.nan, np.sqrt(5), np.sqrt(17), np.sqrt(37)]),
    ("slope", [np.nan, 2., 2., 2.]),
])
def test_known_two_observation_results(name, expected):
    result = getattr(features, name)(pd.Series([1., 3., 5., 7.]), window=2)
    np.testing.assert_allclose(result, expected, rtol=1e-6, equal_nan=True)


def test_clipping_uses_previous_quantile_window():
    result = features.rolling_clip(pd.Series([1., 3., 5., 7.]), window=2, lower_q=.25, upper_q=.75)
    np.testing.assert_allclose(result, [np.nan, np.nan, 2.5, 4.5], equal_nan=True)


def test_linear_fit_reports_local_intercept_and_defined_flat_r2():
    slope, intercept, r2 = features.rolling_linear_regression(pd.Series([1., 3., 5., 7.]), window=2)
    np.testing.assert_allclose(slope, [np.nan, 2., 2., 2.], equal_nan=True)
    np.testing.assert_allclose(intercept, [np.nan, 1., 3., 5.], equal_nan=True)
    np.testing.assert_allclose(r2, [np.nan, 1., 1., 1.], equal_nan=True)
    slope, _, r2 = features.rolling_linear_regression(pd.Series([2.] * 5), window=3)
    assert slope.iloc[-1] == 0 and r2.iloc[-1] == 1


@pytest.mark.parametrize("name", ["rolling_sum", "rolling_mean", "rolling_std", "rms", "slope"])
def test_nonfinite_values_invalidate_affected_complete_windows(name):
    values = pd.Series([1., 2., np.inf, 4., 5., 6.])
    result = getattr(features, name)(values, window=2)
    assert result.iloc[2:4].isna().all()
    assert np.isfinite(result.iloc[4:]).all()


def test_partial_windows_shift_and_sample_std_are_explicit():
    values = pd.Series([1., 3., 5.])
    np.testing.assert_allclose(features.rolling_mean(values, window=3, min_periods=1, shift=1), [np.nan, 1., 2.], equal_nan=True)
    assert features.rolling_std(values, window=2, ddof=1).iloc[-1] == pytest.approx(np.sqrt(2))
    with pytest.raises(ValueError, match="shift"):
        features.rolling_mean(values, window=2, shift=-1)


def test_full_precision_moments_are_not_rounded_before_bollinger_arithmetic():
    values = pd.Series([1., 1.+2e-8, 1.+4e-8], name="price")
    result = features.bollinger_bands(values, window=3, n_std=2)
    expected_mean = 1.+2e-8
    expected_std = np.std(values.to_numpy(), ddof=0)
    assert result.bb_ma_3.iloc[-1] == pytest.approx(expected_mean, abs=1e-15)
    assert result['bb_upper_3_2'].iloc[-1] == pytest.approx(expected_mean+2*expected_std, abs=1e-15)
    assert result.bb_ma_3.iloc[-1] != float(features.rolling_mean(values, window=3).iloc[-1])


def test_constant_and_one_observation_slopes_keep_their_existing_contracts():
    values = pd.Series([4.]*8)
    slope, intercept, r2 = features.rolling_linear_regression(values, window=3)
    np.testing.assert_array_equal(slope.iloc[2:], 0)
    np.testing.assert_array_equal(intercept.iloc[2:], 4)
    np.testing.assert_array_equal(r2.iloc[2:], 1)
    assert features.slope(values, window=1).isna().all()
