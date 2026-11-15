"""Causal path efficiency with explicit continuity and flat-path conventions."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal
from systematic_trading.features import efficiency_ratio
from systematic_trading.data import gap_diagnostics


def prices(values, unit="ns"):
    return pd.Series(values, index=pd.date_range("2025-01-01", periods=len(values), freq="15min", tz="UTC").as_unit(unit), name="close", dtype=float)


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
@pytest.mark.parametrize("direction", [1., -1.])
def test_monotonic_paths_have_unit_efficiency_with_correct_sign(unit, direction):
    s = prices(np.arange(8) * direction + 100, unit)
    unsigned = efficiency_ratio(s, window=3)
    signed = efficiency_ratio(s, window=3, signed=True)
    assert unsigned.iloc[:3].isna().all()
    np.testing.assert_array_equal(unsigned.iloc[3:], np.ones(5))
    np.testing.assert_array_equal(signed.iloc[3:], np.ones(5) * direction)
    assert unsigned.index.equals(s.index) and unsigned.dtype == np.dtype("float64")


def test_zigzag_flat_and_epsilon_floor_values():
    zigzag = efficiency_ratio(prices([100, 110, 100, 110]), window=3)
    assert zigzag.iloc[-1] == pytest.approx(1 / 3)
    for signed in [False, True]:
        flat = efficiency_ratio(prices([100] * 6), window=3, signed=signed)
        np.testing.assert_array_equal(flat.iloc[3:], [0.] * 3)
    tiny = efficiency_ratio(prices([1., 1.5]), window=1, epsilon=1.)
    assert tiny.iloc[-1] == .5


def test_gap_has_no_implicit_effect_and_supplied_continuity_controls_warmup():
    s = prices(np.arange(20, dtype=float))
    s.index = s.index[:10].append(s.index[10:] + pd.Timedelta(hours=2))
    before = s.copy(deep=True)
    default = efficiency_ratio(s, window=3)
    assert default.iloc[10:14].eq(1.).all()
    counts = gap_diagnostics(s.index, expected_bar_minutes=15).contiguous_bars
    result = efficiency_ratio(s, window=3, contiguous_bars=counts)
    assert result.iloc[10:13].isna().all() and result.iloc[13] == 1.
    assert_series_equal(result.iloc[:15], efficiency_ratio(s.iloc[:15], window=3, contiguous_bars=counts.iloc[:15]))
    changed = s.copy()
    changed.iloc[15:] *= 100
    assert_series_equal(result.iloc[:15], efficiency_ratio(changed, window=3, contiguous_bars=counts).iloc[:15])
    assert_series_equal(s, before)


def test_missing_observations_are_preserved_without_filling():
    s = prices([1., 2., np.nan, 4., 5., 6., 7.])
    result = efficiency_ratio(s, window=2)
    assert result.iloc[2:5].isna().all()
    assert result.iloc[5] == 1.
    assert result.index.equals(s.index)
    assert efficiency_ratio(s.iloc[:0], window=2).empty


@pytest.mark.parametrize("values", [[1., np.inf, 2.], [1., -np.inf, 2.], [1., "invalid", 2.]])
def test_invalid_price_observations_are_rejected(values):
    s = pd.Series(values, index=pd.date_range("2025-01-01", periods=3, freq="min"))
    with pytest.raises(ValueError, match="prices"):
        efficiency_ratio(s, window=2)


@pytest.mark.parametrize("window", [True, 0, -1, 1.5])
def test_window_must_be_a_positive_python_integer(window):
    with pytest.raises(ValueError, match="window"):
        efficiency_ratio(prices([1., 2.]), window=window)


@pytest.mark.parametrize("epsilon", [True, 0., -1., np.nan, np.inf])
def test_epsilon_must_be_positive_and_finite(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        efficiency_ratio(prices([1., 2.]), window=1, epsilon=epsilon)


@pytest.mark.parametrize("index", [pd.RangeIndex(5), pd.Index([2, 0, 0, 3, 1]),
                                  pd.DatetimeIndex(["2025-01-02", "2025-01-01", None, "2025-01-01", "2025-01-03"])])
def test_efficiency_accepts_supplied_observation_order_without_time_validation(index):
    s = pd.Series([1., 2., 3., 4., 5.], index=index)
    result = efficiency_ratio(s, window=2)
    np.testing.assert_array_equal(result, [np.nan, np.nan, 1., 1., 1.])
    assert result.index.equals(index)
    with pytest.raises(TypeError):
        efficiency_ratio(s, window=2, bar_minutes=1)


def test_supplied_continuity_does_not_mutate_or_recalculate_counters(monkeypatch):
    from systematic_trading.data import gaps
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected inferred gap calculation")
    monkeypatch.setattr(gaps, "gap_diagnostics", forbidden)
    s = pd.Series([1., 2., 3., 4., 5.], index=[2, 0, 0, 3, 1])
    counts = pd.Series([1., 2., 3., np.nan, 0.], index=s.index)
    before = counts.copy(deep=True)
    result = efficiency_ratio(s, window=2, contiguous_bars=counts)
    np.testing.assert_array_equal(result, [np.nan, np.nan, 1., np.nan, np.nan])
    assert_series_equal(counts, before, check_exact=True)
    assert efficiency_ratio(s, window=2).iloc[-1] == 1.


@pytest.mark.parametrize("bad", [-1., .5, np.inf, -np.inf])
def test_invalid_explicit_continuity_counts_raise(bad):
    s = prices([1., 2., 3.])
    counts = pd.Series([1., 2., bad], index=s.index)
    with pytest.raises(ValueError, match="contiguous_bars"):
        efficiency_ratio(s, window=1, contiguous_bars=counts)


def test_supplied_continuity_must_be_a_series_with_the_same_index():
    s = prices([1., 2., 3.])
    with pytest.raises(TypeError):
        efficiency_ratio(s, window=1, contiguous_bars=[1, 2, 3])
    with pytest.raises(ValueError, match="identical indices"):
        efficiency_ratio(s, window=1, contiguous_bars=pd.Series([1, 2, 3]))


def test_additive_denominator_preserves_floor_default_and_reuses_path(monkeypatch):
    from systematic_trading.features import efficiency
    source = prices([1., 2., 3., 4.])
    ordinary = efficiency_ratio(source, window=2, epsilon=1.)
    additive = efficiency_ratio(source, window=2, epsilon=1., denominator_policy="add")
    np.testing.assert_allclose(ordinary, [np.nan, np.nan, 1., 1.], equal_nan=True)
    np.testing.assert_allclose(additive, [np.nan, np.nan, 2/3, 2/3], equal_nan=True)
    increments = source.diff().abs()
    before = increments.copy()
    original = pd.Series.diff
    def forbidden(self, *args, **kwargs):raise AssertionError("Supplied increments recomputed")
    monkeypatch.setattr(pd.Series, "diff", forbidden)
    reused = efficiency_ratio(source, window=2, absolute_changes=increments, denominator_policy="add", epsilon=1.)
    assert_series_equal(reused, additive, check_exact=True)
    assert_series_equal(increments, before, check_exact=True)
    with pytest.raises(ValueError):efficiency_ratio(source, window=2, absolute_changes=-increments)
    with pytest.raises(ValueError):efficiency_ratio(source, window=2, denominator_policy="mask")
