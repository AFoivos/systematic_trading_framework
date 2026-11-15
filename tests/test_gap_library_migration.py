"""Explicit elapsed measurements and counters without market/quality policies."""
from __future__ import annotations

from dataclasses import fields, FrozenInstanceError
from datetime import datetime
import inspect

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_index_equal, assert_series_equal
from systematic_trading.data import GapDiagnostics, gap_diagnostics


NUMERIC_FIELDS = {"elapsed_minutes", "elapsed_bars", "missing_minutes"}
COUNTERS = {"post_gap_age", "contiguous_bars"}


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_storage_units_preserve_real_minutes_original_index_and_counters(unit):
    index = pd.date_range("2025-01-01", periods=5, freq="15min", tz="UTC", name="time").as_unit(unit)
    before = index.copy(deep=True)
    result = gap_diagnostics(index, expected_bar_minutes=15)
    np.testing.assert_array_equal(result.elapsed_minutes, [np.nan, 15., 15., 15., 15.])
    np.testing.assert_array_equal(result.elapsed_bars, [np.nan, 1., 1., 1., 1.])
    np.testing.assert_array_equal(result.missing_minutes, [np.nan, 0., 0., 0., 0.])
    np.testing.assert_array_equal(result.contiguous_bars, [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(result.post_gap_age, [0, 1, 2, 3, 4])
    assert not result.is_gap.any()
    for field in fields(result):
        assert_index_equal(getattr(result, field.name).index, index)
    assert_index_equal(index, before)


def test_gap_comparison_measurements_and_counters_have_independent_frozen_values():
    origin = pd.Timestamp("2025-01-01", tz="UTC")
    index = pd.DatetimeIndex([origin + pd.Timedelta(minutes=m) for m in [0, 15, 45, 120, 210, 660]])
    result = gap_diagnostics(index, expected_bar_minutes=15)
    assert result.is_gap.tolist() == [False, False, True, True, True, True]
    np.testing.assert_array_equal(result.elapsed_minutes, [np.nan, 15., 30., 75., 90., 450.])
    np.testing.assert_array_equal(result.missing_minutes, [np.nan, 0., 15., 60., 75., 435.])
    np.testing.assert_array_equal(result.contiguous_bars, [1, 2, 1, 1, 1, 1])
    np.testing.assert_array_equal(result.post_gap_age, [0, 1, 0, 0, 0, 0])


def test_tolerance_is_explicit_in_minutes_and_only_changes_comparison_and_counters():
    start = pd.Timestamp("2025-01-01")
    index = pd.DatetimeIndex([start + pd.Timedelta(minutes=m) for m in [0., 1., 2.5, 4.]])
    zero = gap_diagnostics(index, expected_bar_minutes=1)
    tolerant = gap_diagnostics(index, expected_bar_minutes=1, tolerance_minutes=.5)
    assert zero.is_gap.tolist() == [False, False, True, True]
    assert tolerant.is_gap.tolist() == [False, False, False, False]
    np.testing.assert_array_equal(tolerant.contiguous_bars, [1, 2, 3, 4])
    for name in NUMERIC_FIELDS:
        assert_series_equal(getattr(zero, name), getattr(tolerant, name), check_exact=True)
    assert gap_diagnostics(index, expected_bar_minutes=1, tolerance_minutes=.49).is_gap.iloc[-1]
    for nanos in [1, 59, 61]:
        idx = pd.DatetimeIndex([start, start + pd.Timedelta(minutes=1) + pd.Timedelta(nanos, unit="ns")])
        assert gap_diagnostics(idx, expected_bar_minutes=1).is_gap.iloc[-1]


@pytest.mark.parametrize("start", ["2025-03-30 00:00", "2025-10-26 00:00"])
def test_dst_uses_absolute_elapsed_time_and_keeps_timezone(start):
    index = pd.date_range(start, periods=10, freq="h", tz="Europe/Athens")
    result = gap_diagnostics(index, expected_bar_minutes=60)
    np.testing.assert_array_equal(result.elapsed_minutes, [np.nan] + [60.] * 9)
    assert not result.is_gap.any()
    assert_index_equal(result.elapsed_minutes.index, index)


def test_equal_elapsed_intervals_have_equal_results_across_weekend_and_weekday(monkeypatch):
    weekend = pd.DatetimeIndex(["2025-01-03 23:00", "2025-01-06 00:00"], tz="UTC")
    weekday = pd.DatetimeIndex(["2025-01-06 23:00", "2025-01-09 00:00"], tz="UTC")
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected calendar construction")
    monkeypatch.setattr(pd, "date_range", forbidden)
    a = gap_diagnostics(weekend, expected_bar_minutes=15)
    b = gap_diagnostics(weekday, expected_bar_minutes=15)
    for field in fields(a):
        np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name))
    assert {field.name for field in fields(a)} == NUMERIC_FIELDS | COUNTERS | {"is_gap"}


@pytest.mark.parametrize("count", [0, 1, 12])
def test_prefix_invariance_initial_unknown_interval_and_empty_typed_contract(count):
    index = pd.date_range("2025-01-01", periods=count, freq="min", tz="UTC")
    result = gap_diagnostics(index, expected_bar_minutes=1)
    assert isinstance(result, GapDiagnostics)
    prefix = gap_diagnostics(index[:6], expected_bar_minutes=1)
    for field in fields(result):
        series = getattr(result, field.name)
        assert_series_equal(getattr(prefix, field.name), series.iloc[:6], check_exact=True)
        dtype = "int64" if field.name in COUNTERS else ("bool" if field.name == "is_gap" else "float64")
        assert series.dtype == np.dtype(dtype)
        if count and field.name in NUMERIC_FIELDS:
            assert pd.isna(series.iloc[0])
    with pytest.raises(FrozenInstanceError):
        result.contiguous_bars = pd.Series(dtype=int)


@pytest.mark.parametrize("index,error", [
    (pd.Index([1, 2]), TypeError),
    (pd.DatetimeIndex(["2025-01-01", pd.NaT]), ValueError),
    (pd.DatetimeIndex(["2025-01-01", "2025-01-01"]), ValueError),
    (pd.DatetimeIndex(["2025-01-02", "2025-01-01"]), ValueError),
])
def test_invalid_chronological_arguments_are_rejected_without_repair(index, error):
    with pytest.raises(error):
        gap_diagnostics(index, expected_bar_minutes=1)


@pytest.mark.parametrize("bar", [True, 0, -1, np.inf, np.nan, "15"])
def test_invalid_bar_durations_are_rejected(bar):
    with pytest.raises(ValueError):
        gap_diagnostics(pd.DatetimeIndex([]), expected_bar_minutes=bar)


@pytest.mark.parametrize("tolerance", [True, -1, np.inf, np.nan, "0"])
def test_invalid_tolerances_are_rejected(tolerance):
    with pytest.raises(ValueError, match="tolerance_minutes"):
        gap_diagnostics(pd.DatetimeIndex([]), expected_bar_minutes=1, tolerance_minutes=tolerance)


def test_retired_public_policy_fields_parameters_and_defaults_are_absent():
    from systematic_trading.data import gaps
    assert list(inspect.signature(gap_diagnostics).parameters) == ["index", "expected_bar_minutes", "tolerance_minutes"]
    for name in ["EXPECTED_BAR_MINUTES", "SMALL_GAP_MAX_MINUTES", "HARD_GAP_MINUTES", "_gap_diagnostics_unchecked"]:
        assert not hasattr(gaps, name)
    with pytest.raises(TypeError):
        gap_diagnostics(pd.DatetimeIndex([]))
    for old in ["small_gap_max_minutes", "hard_gap_minutes"]:
        with pytest.raises(TypeError):
            gap_diagnostics(pd.DatetimeIndex([]), expected_bar_minutes=1, **{old: 5})


def test_wide_timestamp_span_does_not_overflow_int64_nanosecond_difference():
    index = pd.DatetimeIndex(["1700-01-01", "2200-01-01"])
    result = gap_diagnostics(index, expected_bar_minutes=1)
    expected = (datetime(2200, 1, 1) - datetime(1700, 1, 1)).total_seconds()/60.
    assert result.elapsed_minutes.iloc[1] == expected
    assert result.is_gap.iloc[1]


def test_one_elapsed_and_event_age_kernel_serve_all_gap_outputs(monkeypatch):
    from systematic_trading.data import gaps
    from systematic_trading.features import events
    index = pd.date_range("2025-01-01", periods=4, freq="min")
    counts = {"elapsed": 0, "age": 0}
    original_elapsed, original_age = gaps._adjacent_elapsed_minutes, events._bars_since_values
    def elapsed(*args, **kwargs):
        counts["elapsed"] += 1
        return original_elapsed(*args, **kwargs)
    def age(*args, **kwargs):
        counts["age"] += 1
        return original_age(*args, **kwargs)
    monkeypatch.setattr(gaps, "_adjacent_elapsed_minutes", elapsed)
    monkeypatch.setattr(events, "_bars_since_values", age)
    assert gap_diagnostics(index, expected_bar_minutes=1).contiguous_bars.tolist() == [1, 2, 3, 4]
    assert counts == {"elapsed": 1, "age": 1}
