"""Independent clock, duration and cyclical-transform contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from systematic_trading.data import convert_timezone, elapsed_time, hour_interval_mask
from systematic_trading.features import cyclical_encoding


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
@pytest.mark.parametrize("timezone", ["UTC", "America/New_York", "Europe/London"])
def test_conversion_preserves_instants_order_name_and_storage(unit, timezone):
    index = pd.DatetimeIndex(["2024-03-10 07:00", "2024-03-10 06:30", None,
                              "2024-03-10 07:00"], tz="UTC", name="observation").as_unit(unit)
    before = index.copy(deep=True)
    actual = convert_timezone(index, timezone=timezone)
    assert actual.unit == unit
    assert actual.name == index.name
    np.testing.assert_array_equal(actual.asi8, index.asi8)
    assert_index_equal(actual.tz_convert("UTC"), index)
    assert_index_equal(index, before)


def test_naive_timezone_and_dst_choices_are_explicit():
    naive = pd.DatetimeIndex(["2024-03-10 02:30"])
    with pytest.raises(ValueError, match="naive_timezone"):
        convert_timezone(naive, timezone="UTC")
    with pytest.raises(Exception, match="2024-03-10 02:30"):
        convert_timezone(naive, timezone="UTC", naive_timezone="America/New_York")
    actual = convert_timezone(naive, timezone="UTC", naive_timezone="America/New_York",
                              nonexistent="shift_forward")
    assert actual[0] == pd.Timestamp("2024-03-10 07:00Z")
    repeated = pd.DatetimeIndex(["2024-11-03 01:30"] * 2)
    actual = convert_timezone(repeated, timezone="UTC", naive_timezone="America/New_York",
                              ambiguous=[True, False])
    assert actual.tolist() == [pd.Timestamp("2024-11-03 05:30Z"), pd.Timestamp("2024-11-03 06:30Z")]
    assert convert_timezone(naive, timezone="UTC", naive_timezone="America/New_York",
                            nonexistent="NaT").isna().all()


@pytest.mark.parametrize("storage", ["ns", "us", "ms", "s"])
@pytest.mark.parametrize("unit,expected", [("seconds", [3600., -1800., np.nan]),
                                          ("minutes", [60., -30., np.nan]),
                                          ("hours", [1., -.5, np.nan]),
                                          ("days", [1/24, -1/48, np.nan])])
def test_elapsed_duration_is_positional_and_measures_actual_instants(storage, unit, expected):
    target = pd.DatetimeIndex(["2024-03-10 07:30Z", "2024-03-10 07:30Z", None], name="t").as_unit(storage)
    reference = pd.DatetimeIndex(["2024-03-10 06:30Z", "2024-03-10 08:00Z", None]).as_unit(storage)
    result = elapsed_time(target.tz_convert("America/New_York"), reference, unit=unit)
    np.testing.assert_allclose(result, expected, rtol=0, atol=0, equal_nan=True)
    assert_index_equal(result.index, target.tz_convert("America/New_York"))
    assert result.dtype == np.dtype("float64")


def test_elapsed_naive_empty_and_invalid_arguments():
    index = pd.date_range("2025-01-01", periods=3, freq="h")
    np.testing.assert_array_equal(elapsed_time(index, index - pd.Timedelta(minutes=5)), [5., 5., 5.])
    assert elapsed_time(index[:0], index[:0]).empty
    with pytest.raises(ValueError, match="equal lengths"):
        elapsed_time(index, index[:1])
    with pytest.raises(ValueError, match="both"):
        elapsed_time(index, index.tz_localize("UTC"))
    with pytest.raises(ValueError, match="unit"):
        elapsed_time(index, index, unit="bars")
    with pytest.raises(TypeError):
        elapsed_time(list(index), index)


@pytest.mark.parametrize("start,end,expected", [
    (7, 10, [False, True, True, False, False, False]),
    (22, 3, [True, False, False, False, True, False]),
    (0, 24, [True, True, True, True, True, False]),
    (7, 7, [True, True, True, True, True, False]),
])
def test_hour_mask_half_open_overnight_full_day_and_nat(start, end, expected):
    index = pd.DatetimeIndex(["2025-01-01 02:59", "2025-01-01 07:00", "2025-01-01 09:59",
                              "2025-01-01 10:00", "2025-01-01 22:00", None], tz="UTC", name="clock")
    result = hour_interval_mask(index, start_hour=start, end_hour=end)
    assert result.tolist() == expected
    assert result.dtype == bool
    assert_index_equal(result.index, index)
    local = index.tz_convert("America/New_York")
    assert hour_interval_mask(local, start_hour=7, end_hour=10).tolist() != hour_interval_mask(
        index, start_hour=7, end_hour=10).tolist()


@pytest.mark.parametrize("start,end", [(True, 4), (1.0, 4), (-1, 5), (24, 5), (3, 25), (3, False)])
def test_invalid_hour_bounds_raise(start, end):
    with pytest.raises(ValueError):
        hour_interval_mask(pd.DatetimeIndex([]), start_hour=start, end_hour=end)


@pytest.mark.parametrize("period", [4., 5., 7., 24., 1440.])
def test_cyclical_encoding_preserves_full_precision_and_nonfinite_policy(period):
    values = pd.Series([0., 1., -1., period/4, period, np.nan, np.inf, -np.inf],
                       index=pd.Index([3, 1, 1, 7, 2, 0, 8, 9], name="row"))
    before = values.copy(deep=True)
    angle = 2.0*np.pi*values.replace([np.inf, -np.inf], np.nan)/period
    expected = pd.DataFrame({"sin": np.sin(angle), "cos": np.cos(angle)})
    result = cyclical_encoding(values, period=period)
    assert_frame_equal(result, expected, check_exact=True)
    assert_series_equal(values, before, check_exact=True)
    assert (result.dtypes == "float64").all()
    changed = values.copy()
    changed.iloc[4:] = 123.
    assert_frame_equal(result.iloc[:4], cyclical_encoding(changed, period=period).iloc[:4], check_exact=True)


@pytest.mark.parametrize("period", [0, -1, True, np.nan, np.inf, "24"])
def test_invalid_period_is_rejected(period):
    with pytest.raises(ValueError):
        cyclical_encoding(pd.Series([1.]), period=period)


def test_cyclic_cardinal_values_and_empty_inputs():
    result = cyclical_encoding(pd.Series([0., 1., 2., 3.]), period=4.)
    np.testing.assert_allclose(result.sin, [0., 1., 0., -1.], atol=2e-16)
    np.testing.assert_allclose(result.cos, [1., 0., -1., 0.], atol=2e-16)
    result = cyclical_encoding(pd.Series([], dtype=float), period=24.)
    assert result.shape == (0, 2) and (result.dtypes == "float64").all()
    with pytest.raises(TypeError):
        cyclical_encoding([1., 2.], period=24.)


def test_sine_and_cosine_share_the_same_computed_angle(monkeypatch):
    from systematic_trading.features import transforms
    sin, cos = np.sin, np.cos
    angles = []
    def record_sin(angle):
        angles.append(angle)
        return sin(angle)
    def record_cos(angle):
        angles.append(angle)
        return cos(angle)
    monkeypatch.setattr(transforms.np, "sin", record_sin)
    monkeypatch.setattr(transforms.np, "cos", record_cos)
    result = cyclical_encoding(pd.Series([0., 1., 2.]), period=4.)
    np.testing.assert_allclose(result.sin, [0., 1., 0.], atol=2e-16)
    assert len(angles) == 2 and angles[0] is angles[1]
