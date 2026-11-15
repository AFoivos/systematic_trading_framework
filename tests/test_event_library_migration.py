"""Frozen/simple event calculations, missing-state semantics and ownership."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features


def test_event_ages_current_and_strictly_previous_events():
    events = pd.Series([False, True, True, False, None, False, True], name="events")
    np.testing.assert_allclose(features.bars_since_event(events), [np.nan, 0, 0, 1, 2, 3, 0], equal_nan=True)
    np.testing.assert_allclose(features.bars_since_event(events, include_current=False),
                               [np.nan, np.nan, 1, 1, 2, 3, 4], equal_nan=True)
    assert features.bars_since_event(events).dtype == np.dtype("float64")
    assert features.bars_since_event(pd.Series([False]*5)).isna().all()


def test_event_pulses_preserve_initial_false_reference_and_missing_reset():
    events = pd.Series([True, True, None, True, False, True], name="events")
    result = features.event_pulses(events)
    assert_series_equal(result, pd.Series([True, False, False, True, False, True], name="events"))


def test_signed_run_lengths_reset_on_zero_and_nonfinite_values():
    values = pd.Series([1., 2., 0., -1., -2., np.nan, 1., np.inf, -1.])
    result = features.signed_run_lengths(values)
    np.testing.assert_array_equal(result.positive, [1, 2, 0, 0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(result.negative, [0, 0, 0, 1, 2, 0, 0, 0, 1])
    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)


def test_cusum_emits_before_threshold_reset_and_clears_missing_state():
    values = pd.Series([1., 1., -.5, -3., np.nan, 1.])
    result = features.cusum_scores(values, threshold=2)
    np.testing.assert_allclose(result.positive, [np.tanh(.5), np.tanh(1), 0, 0, np.nan, np.tanh(.5)], equal_nan=True)
    np.testing.assert_allclose(result.negative, [0, 0, -np.tanh(.25), -np.tanh(1.75), np.nan, 0], equal_nan=True)


@pytest.mark.parametrize("name", ["bars_since_event", "event_pulses", "signed_run_lengths", "cusum_scores"])
def test_events_preserve_empty_index_and_read_no_future_observations(name):
    index = pd.date_range("2025-01-01", periods=24, freq="15min", tz="UTC")
    values = pd.Series(np.sin(np.arange(24)), index=index, name="x")
    before = values.copy(deep=True)
    fn = getattr(features, name)
    full = fn(values)
    compare = assert_frame_equal if isinstance(full, pd.DataFrame) else assert_series_equal
    compare(full.iloc[:12], fn(values.iloc[:12]), check_exact=True)
    empty = fn(values.iloc[:0])
    assert empty.empty and empty.index.equals(index[:0])
    assert_series_equal(values, before)


@pytest.mark.parametrize("threshold", [0, -1, np.inf, np.nan, True])
def test_cusum_threshold_domain(threshold):
    with pytest.raises(ValueError):
        features.cusum_scores(pd.Series([1.]), threshold=threshold)


def test_sample_entropy_retains_pair_counts_and_flat_window_rule():
    values = pd.Series([1., 2.]*4)
    result = features.sample_entropy(values, window=8)
    assert result.iloc[:7].isna().all()
    assert result.iloc[-1] == pytest.approx(np.log(9/6), rel=1e-15)
    assert features.sample_entropy(pd.Series([3.]*8), window=8).iloc[-1] == 0
    assert pd.isna(features.sample_entropy(pd.Series(np.arange(8, dtype=float)), window=8).iloc[-1])
    values.iloc[4] = np.inf
    assert features.sample_entropy(values, window=8).isna().all()


@pytest.mark.parametrize("kwargs", [{"window": 7}, {"window": True}, {"tolerance_scale": 0}, {"tolerance_scale": np.nan}])
def test_sample_entropy_argument_domain(kwargs):
    with pytest.raises(ValueError):
        features.sample_entropy(pd.Series([1.]*8), **kwargs)
