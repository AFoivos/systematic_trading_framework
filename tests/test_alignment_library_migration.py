"""Independent availability, whole-row matching and purity contracts."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import builtins
import socket

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from systematic_trading.data import AsOfAlignment, align_asof, convert_timezone, elapsed_time, hour_interval_mask
from systematic_trading.features import cyclical_encoding


@pytest.mark.parametrize("source_unit", ["ns", "us", "ms", "s"])
@pytest.mark.parametrize("target_unit", ["ns", "us", "ms", "s"])
@pytest.mark.parametrize("exact", [True, False])
def test_matching_preserves_unsorted_duplicate_targets_units_and_zones(source_unit, target_unit, exact):
    source_index = pd.date_range("2025-01-01 10:00", periods=3, freq="h", tz="UTC").as_unit(source_unit)
    source = pd.DataFrame({"value": [10., 20., 30.]}, index=source_index)
    target = pd.DatetimeIndex(["2025-01-01 11:30Z", "2025-01-01 09:30Z",
                              "2025-01-01 11:30Z", "2025-01-01 12:00Z", None],
                             name="decision").tz_convert("America/New_York").as_unit(target_unit)
    result = align_asof(source, target, allow_exact_matches=exact)
    np.testing.assert_allclose(result.values.value, [20., np.nan, 20., 30. if exact else 20., np.nan], equal_nan=True)
    assert result.matched.tolist() == [True, False, True, True, False]
    assert_series_equal(result.matched, result.within_tolerance.rename("matched"))
    for field in (result.values, result.available_at, result.age, result.matched, result.within_tolerance):
        assert_index_equal(field.index, target)
    np.testing.assert_allclose(result.age.dt.total_seconds(), [1800., np.nan, 1800., 0. if exact else 3600., np.nan], equal_nan=True)
    assert str(result.available_at.dt.tz) == "UTC"
    assert result.available_at.dtype.unit == source_unit


def test_availability_controls_release_and_no_cell_is_backfilled():
    source = pd.DataFrame({"value": [10., np.nan], "matched": [1., 2.],
                           "available_at": [4., 5.], "age": [8., 9.]}, index=["event-a", "event-b"])
    release = pd.Series(pd.to_datetime(["2025-01-01 10:05Z", "2025-01-01 11:05Z"]), index=source.index)
    target = pd.DatetimeIndex(["2025-01-01 10:00Z", "2025-01-01 11:00Z", "2025-01-01 11:05Z"])
    result = align_asof(source, target, available_at=release)
    assert result.matched.tolist() == [False, True, True]
    np.testing.assert_allclose(result.values.value, [np.nan, 10., np.nan], equal_nan=True)
    np.testing.assert_allclose(result.values.matched, [np.nan, 1., 2.], equal_nan=True)
    assert list(result.values) == list(source)
    assert result.available_at.iloc[-1] == release.iloc[-1]
    assert_frame_equal(result.values, align_asof(source, target, available_at=pd.DatetimeIndex(release)).values)


@pytest.mark.parametrize("age,within", [(None, [True, True, True]),
                                        ("0s", [True, False, False]),
                                        ("30min", [True, True, False])])
def test_tolerance_is_inclusive_elapsed_time_and_retains_stale_metadata(age, within):
    source = pd.DataFrame({"x": [4.]}, index=pd.DatetimeIndex(["2024-03-10 06:30Z"]))
    target = pd.DatetimeIndex(["2024-03-10 06:30Z", "2024-03-10 07:00Z", "2024-03-10 07:01Z"]).tz_convert("America/New_York")
    result = align_asof(source, target, max_age=age)
    assert result.matched.all()
    assert result.within_tolerance.tolist() == within
    assert result.available_at.eq(source.index[0]).all()
    np.testing.assert_array_equal(result.age.dt.total_seconds(), [0., 1800., 1860.])
    assert result.values.x.notna().tolist() == within
    with pytest.raises(FrozenInstanceError):
        result.values = pd.DataFrame()


@pytest.mark.parametrize("source_size,target_size", [(0, 0), (0, 3), (3, 0)])
@pytest.mark.parametrize("zone", [None, "UTC"])
def test_empty_inputs_keep_columns_and_target_contract(source_size, target_size, zone):
    index = pd.date_range("2025-01-01", periods=3, freq="h", tz=zone, name="clock").as_unit("s")
    source = pd.DataFrame({"value": np.arange(source_size, dtype=float)}, index=index[:source_size])
    result = align_asof(source, index[:target_size], max_age="1h")
    assert result.values.shape == (target_size, 1)
    assert result.available_at.dtype == index.dtype
    assert not result.matched.any()
    assert not result.within_tolerance.any()
    assert result.age.isna().all()
    assert result.values.value.isna().all()


@pytest.mark.parametrize("timestamps", [["2025-01-02", "2025-01-01"],
                                         ["2025-01-01", "2025-01-01"], [None, "2025-01-01"]])
def test_invalid_availability_is_rejected_without_repair(timestamps):
    index = pd.DatetimeIndex(timestamps)
    source = pd.DataFrame({"x": [1., 2.]}, index=index)
    before = source.copy(deep=True)
    with pytest.raises(ValueError, match="sorted, unique and non-NaT"):
        align_asof(source, pd.DatetimeIndex(["2025-01-03"]))
    assert_frame_equal(source, before)


@pytest.mark.parametrize("age", ["-1s", pd.NaT, "NaT", 0, True, float("inf")])
def test_invalid_tolerance_is_rejected(age):
    index = pd.date_range("2025-01-01", periods=2, freq="h")
    with pytest.raises((ValueError, TypeError)):
        align_asof(pd.DataFrame({"x": [1., 2.]}, index=index), index, max_age=age)


def test_invalid_arguments_and_mixed_awareness_are_rejected():
    index = pd.date_range("2025-01-01", periods=2, freq="h")
    source = pd.DataFrame({"x": [1., 2.]}, index=index)
    for kwargs in [{"available_at": index[:1]},
                   {"available_at": pd.Series(index, index=index[::-1])},
                   {"available_at": pd.Series(["a", "b"], index=index)},
                   {"available_at": list(index)}, {"allow_exact_matches": "yes"}]:
        with pytest.raises((TypeError, ValueError)):
            align_asof(source, index, **kwargs)
    with pytest.raises(ValueError, match="both"):
        align_asof(source, index.tz_localize("UTC"))
    with pytest.raises(TypeError):
        align_asof(source.reset_index(drop=True), index)
    with pytest.raises(TypeError):
        align_asof(source, list(index))


def test_future_observations_cannot_change_past_matches():
    index = pd.date_range("2025-01-01", periods=8, freq="h", tz="UTC")
    source = pd.DataFrame({"x": np.arange(8, dtype=float)}, index=index)
    before = source.copy(deep=True)
    changed = source.copy(deep=True)
    changed.iloc[4:] = -1000.
    original = align_asof(source, index[:4])
    modified = align_asof(changed, index[:4])
    truncated = align_asof(source.iloc[:4], index[:4])
    for name in AsOfAlignment.__dataclass_fields__:
        a, b, c = (getattr(x, name) for x in (original, modified, truncated))
        if isinstance(a, pd.DataFrame):
            assert_frame_equal(a, b, check_exact=True)
            assert_frame_equal(a, c, check_exact=True)
        else:
            assert_series_equal(a, b, check_exact=True)
            assert_series_equal(a, c, check_exact=True)
    original.values.iloc[0, 0] = -999.
    original.available_at.iloc[0] = pd.NaT
    assert_frame_equal(source, before, check_exact=True)


def test_calculations_are_deterministic_without_io_environment_or_randomness(monkeypatch):
    index = pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    source = pd.DataFrame({"x": [1., 2., 3., 4.]}, index=index)
    values = source.x.copy()
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected I/O or hidden randomness")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    monkeypatch.setattr(np.random, "random", forbidden)
    import os
    monkeypatch.setattr(os, "getenv", forbidden)
    for _ in range(2):
        assert_frame_equal(align_asof(source, index).values, source)
        assert_index_equal(convert_timezone(index, timezone="UTC"), index)
        assert elapsed_time(index, index).eq(0).all()
        assert hour_interval_mask(index, start_hour=0, end_hour=24).all()
        assert cyclical_encoding(values, period=4.).shape == (4, 2)


def test_one_match_indexer_and_one_age_calculation_serve_all_columns(monkeypatch):
    from systematic_trading.data import alignment
    counts = {"positions": 0, "elapsed": 0}
    positions, elapsed = alignment._asof_positions, alignment._elapsed_values
    def count_positions(*args, **kwargs):
        counts["positions"] += 1
        return positions(*args, **kwargs)
    def count_elapsed(*args, **kwargs):
        counts["elapsed"] += 1
        return elapsed(*args, **kwargs)
    monkeypatch.setattr(alignment, "_asof_positions", count_positions)
    monkeypatch.setattr(alignment, "_elapsed_values", count_elapsed)
    index = pd.date_range("2025-01-01", periods=3, freq="h")
    source = pd.DataFrame({f"column_{i}": [i, i+1, i+2] for i in range(50)}, index=index)
    result = align_asof(source, index, max_age="30min")
    assert_frame_equal(result.values, source)
    assert counts == {"positions": 1, "elapsed": 1}


def test_explicit_numpy_timedelta_and_empty_value_columns():
    index = pd.date_range("2025-01-01", periods=2, freq="h")
    result = align_asof(pd.DataFrame(index=index), index, max_age=np.timedelta64(0, "s"))
    assert result.values.shape == (2, 0)
    assert result.matched.all() and result.within_tolerance.all()
