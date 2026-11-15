"""Independent first-touch, ambiguity, positional-time and purity contracts."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import builtins
import os
import socket

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_series_equal
from systematic_trading.targets import BarrierTouch, first_barrier_touch, resolve_barrier_tie
from systematic_trading.targets import barriers


def path():
    index = pd.Index([7, 3, 3, 0], name="supplied_row")
    return pd.Series([100., 100.5, 102., 104.], index=index), pd.Series([100., 99.5, 99., 98.], index=index)


def scan(high, low, **kwargs):
    options = dict(upper=102., lower=98., tie_break="ambiguous")
    options.update(kwargs)
    return first_barrier_touch(high, low, **options)


def test_first_inclusive_touch_is_one_immutable_combined_result():
    high, low = path()
    before = high.copy(deep=True), low.copy(deep=True)
    result = scan(high, low)
    assert result == BarrierTouch("upper", 2, 102.)
    assert result.position == 2 and high.index[result.position] == 3
    with pytest.raises(FrozenInstanceError):result.position = 0
    assert_series_equal(high, before[0], check_exact=True)
    assert_series_equal(low, before[1], check_exact=True)
    assert scan(high, low, upper=200., lower=99.) == BarrierTouch("lower", 2, 99.)


def test_explicit_half_open_bounds_do_not_infer_entry_or_clip_horizon():
    high, low = path()
    assert scan(high, low, stop=2) == BarrierTouch("none", None, None)
    assert scan(high, low, start=2, stop=3).position == 2
    assert scan(high, low, start=3).kind == "ambiguous"
    assert scan(high, low, start=4, stop=4).kind == "none"
    assert scan(high.iloc[:0], low.iloc[:0]).kind == "none"
    with pytest.raises(ValueError):scan(high, low, stop=5)


@pytest.mark.parametrize("tie,expected", [("ambiguous", "ambiguous"), ("upper", "upper"), ("lower", "lower")])
def test_same_bar_both_touches_are_recorded_even_when_resolved(tie, expected):
    result = scan(pd.Series([103.]), pd.Series([97.]), tie_break=tie)
    assert result.kind == expected and result.position == 0
    assert result.ambiguous and not result.at_open
    assert result.price == (None if tie == "ambiguous" else 102. if tie == "upper" else 98.)


@pytest.mark.parametrize("open_,expected", [(99., "lower"), (100., "ambiguous"), (101., "upper")])
def test_closest_to_open_does_not_invent_an_equal_distance_order(open_, expected):
    result = scan(pd.Series([103.]), pd.Series([97.]), tie_break="closest_to_open", open=pd.Series([open_]))
    assert result.kind == expected and result.ambiguous
    assert resolve_barrier_tie(upper=102., lower=98., tie_break="closest_to_open", open=open_) == expected


@pytest.mark.parametrize("equal", ["upper", "lower", "ambiguous"])
def test_equal_distance_convention_is_explicit(equal):
    assert resolve_barrier_tie(upper=102., lower=98., tie_break="closest_to_open", open=100., equal_distance=equal) == equal
    assert resolve_barrier_tie(upper=102., lower=98., tie_break=equal) == equal


def test_opening_priority_changes_evidence_without_assuming_a_fill_model():
    high, low, opens = pd.Series([104.]), pd.Series([96.]), pd.Series([103.])
    assert scan(high, low, open=opens).kind == "ambiguous"
    result = scan(high, low, open=opens, open_priority=True)
    assert result == BarrierTouch("upper", 0, 103., at_open=True)
    assert scan(pd.Series([np.nan]), pd.Series([np.nan]), open=opens, open_priority=True) == result
    assert scan(high, low, open=pd.Series([97.]), open_priority=True) == BarrierTouch("lower", 0, 97., at_open=True)


@pytest.mark.parametrize("field", ["high", "low", "open"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_missing_required_history_is_not_silently_skipped(field, bad):
    high, low, opens = pd.Series([100., 103.]), pd.Series([100., 97.]), pd.Series([100., 100.])
    {"high": high, "low": low, "open": opens}[field].iloc[0] = bad
    with pytest.raises(ValueError, match="position 0"):
        scan(high, low, open=opens, open_priority=True)
    assert scan(high, low, open=opens, open_priority=True, missing="stop") == BarrierTouch("unavailable", 0, None)


def test_open_is_required_only_where_it_supplies_order_evidence():
    high, low = pd.Series([100., 103.]), pd.Series([100., 99.])
    assert scan(high, low, open=pd.Series([np.nan, np.nan])).kind == "upper"
    with pytest.raises(ValueError):scan(high, low, tie_break="closest_to_open")
    with pytest.raises(ValueError):scan(high, low, open_priority=True)
    with pytest.raises(ValueError):resolve_barrier_tie(upper=102., lower=98., tie_break="closest_to_open")


def test_first_event_does_not_scan_later_missing_or_changed_observations(monkeypatch):
    high, low = pd.Series([100., 102., np.nan, 1000.]), pd.Series([100., 99., np.nan, -1000.])
    original = barriers._barrier_hits_values
    calls = []
    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)
    monkeypatch.setattr(barriers, "_barrier_hits_values", counted)
    result = scan(high, low)
    assert result == BarrierTouch("upper", 1, 102.) and len(calls) == 2
    assert scan(high.iloc[:2], low.iloc[:2]) == result
    high.iloc[2:] = 99999.
    low.iloc[2:] = -99999.
    assert scan(high, low) == result


@pytest.mark.parametrize("kwargs", [{"start": -1}, {"stop": -1}, {"start": 2, "stop": 1},
                                    {"start": True}, {"stop": 1.5}, {"upper": np.inf},
                                    {"upper": 98.}, {"lower": 102.}, {"tie_break": "stop"},
                                    {"equal_distance": "midpoint"}, {"open_priority": 1},
                                    {"missing": "skip"}])
def test_invalid_mathematical_or_timing_arguments_raise(kwargs):
    with pytest.raises(ValueError):scan(*path(), **kwargs)


def test_alignment_non_time_labels_and_no_positive_price_schema():
    high, low = path()
    with pytest.raises(ValueError):scan(high, low.reset_index(drop=True))
    with pytest.raises(ValueError):scan(high, low, open=low.reset_index(drop=True))
    with pytest.raises(TypeError):scan(high.to_numpy(), low)
    negative = first_barrier_touch(pd.Series([-4., -2.]), pd.Series([-6., -5.]), upper=-3., lower=-8., tie_break="ambiguous")
    assert negative == BarrierTouch("upper", 1, -3.)
    index = pd.DatetimeIndex(["2025-01-03", None, "2025-01-01", "2025-01-01"], tz="UTC").as_unit("s")
    high.index = low.index = index
    assert scan(high, low) == BarrierTouch("upper", 2, 102.)
    assert high.index.unit == "s"


def test_raw_compatibility_profiles_keep_old_nonfinite_and_equal_tie_choices():
    assert barriers._resolve_barrier_tie_values(100., 102., 98., tie_break="closest_to_open", equal_distance="midpoint") == 1
    assert barriers._resolve_barrier_tie_values(100., 102., 98., tie_break="closest_to_open", equal_distance="lower") == -1
    assert barriers._barrier_hits_values(np.inf, 100., 102., 98.) == (True, False)
    assert barriers._barrier_hits_values(np.inf, 100., 102., 98., finite_only=True) == (False, False)


def test_no_io_environment_or_hidden_randomness(monkeypatch):
    high, low = path()
    before = high.copy(), low.copy()
    def forbidden(*args, **kwargs):raise AssertionError("Unexpected I/O or hidden state")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    assert scan(high, low) == scan(high, low) == BarrierTouch("upper", 2, 102.)
    assert resolve_barrier_tie(upper=102., lower=98., tie_break="lower") == "lower"
    assert_series_equal(high, before[0], check_exact=True)
    assert_series_equal(low, before[1], check_exact=True)
