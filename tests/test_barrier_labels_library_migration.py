"""Independent path outcomes, timing, ambiguity and compatibility regressions."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from systematic_trading.targets import barrier_labels, triple_barrier_outcomes


def frame():
    index = pd.Index([10, 3, 3, 5, 1, 1], name="supplied_grid")
    return pd.DataFrame({"open": [100., 100., 101., 104., 110., 100.],
                         "high": [150., 102., 106., 111., 110., 102.],
                         "low": [50., 99., 95., 103., 109., 99.],
                         "close": [100., 101., 102., 110., 109., 100.]}, index=index)


def outcomes(bars, **options):
    kw = dict(upper_distance=4., lower_distance=3., horizon=3, entry_at="close",
              entry_delay=0, tie_break="ambiguous", open=bars["open"])
    kw.update(options)
    return triple_barrier_outcomes(bars.high, bars.low, bars.close, **kw)


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("tie,label,price", [("upper", 1, 104.), ("lower", -1, 97.)])
def test_outcome_and_excursions_exclude_unknown_exit_bar_extrema(side, tie, label, price):
    bars = frame()
    before = bars.copy(deep=True)
    result = outcomes(bars, tie_break=tie, side=side)
    row = result.iloc[0]
    risk = 3. if side == 1 else 4.
    assert row.kind == tie and row.ambiguous and not row.at_open
    assert row.label == label and row.side_label == label * side
    assert row.entry_position == 0 and row.exit_position == row.label_position == 2
    assert row.bars_observed == 2 and row.exit_price == price
    assert row.risk_distance == risk
    assert row.gross_return == pytest.approx(side * (price - 100.) / 100.)
    assert row.gross_r == (price - 100.) * side / risk
    observed = [100., 102., 99., 101., price]
    points = [(x - 100.) * side / risk for x in observed]
    assert row.mfe_r == max(points)
    assert row.mae_r == min(points)
    assert result.index.equals(bars.index)
    assert result.label_position.dtype == pd.Int64Dtype()
    assert_frame_equal(bars, before, check_exact=True)


@pytest.mark.parametrize("side,tie,expected", [(1, "profit", 1), (1, "stop", -1),
                                              (-1, "profit", -1), (-1, "stop", 1)])
def test_directional_ties_have_one_mapping_for_both_sides(side, tie, expected):
    row = outcomes(frame(), side=side, tie_break=tie).iloc[0]
    assert row.label == expected and row.side_label == expected * side


def test_close_entry_excludes_entry_bar_and_open_entry_counts_it():
    bars = frame()
    closed = outcomes(bars, horizon=1).iloc[0]
    assert closed.kind == "timeout"
    assert closed.entry_position == 0 and closed.exit_position == 1
    assert closed.bars_observed == 1 and closed.mfe_r == 2 / 3
    opened = outcomes(bars, entry_at="open", entry_delay=2, horizon=1, tie_break="upper").iloc[0]
    assert opened.entry_position == opened.exit_position == 2 and opened.bars_observed == 1
    assert opened.entry_price == 101. and opened.exit_price == 105.
    delayed_close = outcomes(bars, entry_at="close", entry_delay=1, horizon=1, tie_break="upper").iloc[0]
    assert delayed_close.entry_position == 1 and delayed_close.exit_position == 2
    assert delayed_close.entry_price == 101. and delayed_close.exit_price == 105.
    with pytest.raises(ValueError, match="entry_delay"):
        outcomes(bars, entry_at="open", entry_delay=0)


def test_supplied_distances_at_decision_anchor_and_full_horizon_tail():
    bars = frame()
    distances = pd.Series([.02, .002, .001, .04, .05, .01], index=bars.index)
    sides = pd.Series([1, 0, -1, 1, 1, 1], index=bars.index)
    result = outcomes(bars, upper_distance=distances, lower_distance=.01, horizon=3,
                      entry_at="open", entry_delay=2, side=sides, distance_unit="fraction", tie_break="upper")
    assert result.kind.iloc[0] == "upper"
    assert result.iloc[0].upper_barrier == 101. * 1.02
    assert result.iloc[0].lower_barrier == 101. * .99
    assert result.iloc[0].risk_distance == 101. * .01
    assert result.kind.iloc[1] == "no_event"
    assert result.kind.iloc[2:].eq("unavailable_horizon").all()
    assert result.label.iloc[1:].isna().all() and result.label_position.iloc[1:].isna().all()


def test_crossing_open_executes_before_unknown_extrema_and_no_later_closes_are_needed():
    bars = frame()
    bars.iloc[1] = [96., np.nan, np.nan, np.nan]
    result = outcomes(bars, side=pd.Series([1, 0, 0, 0, 0, 0], index=bars.index), open_priority=True, missing="raise")
    row = result.iloc[0]
    assert row.kind == "lower" and row.at_open and not row.ambiguous
    assert row.exit_price == 96. and row.exit_position == row.label_position == 1
    assert row.mfe_r == 0. and row.mae_r == -4 / 3


def test_unknown_path_or_terminal_never_manufactures_timeout_or_label():
    bars = frame()
    sides = pd.Series([1, 0, 0, 0, 0, 0], index=bars.index)
    bars.iloc[1, bars.columns.get_loc("high")] = np.nan
    row = outcomes(bars, side=sides).iloc[0]
    assert row.kind == "unavailable" and pd.isna(row.label_position) and np.isnan(row.gross_r)
    with pytest.raises(ValueError, match="position 1"):
        outcomes(bars, side=sides, missing="raise")
    bars = frame()
    bars.iloc[1, bars.columns.get_loc("close")] = np.nan
    row = outcomes(bars, side=sides, horizon=1).iloc[0]
    assert row.kind == "unavailable" and pd.isna(row.exit_position)
    with pytest.raises(ValueError, match="terminal close"):
        outcomes(bars, side=sides, horizon=1, missing="raise")


def test_intrabar_resolution_is_parent_scoped_and_availability_is_parent_end(monkeypatch):
    bars = frame()
    original = barrier_labels._first_barrier_touch_values
    calls = []
    def counted(*args, **kw):
        calls.append((kw["start"], kw["stop"]))
        return original(*args, **kw)
    monkeypatch.setattr(barrier_labels, "_first_barrier_touch_values", counted)
    args = dict(intrabar_parent=pd.Series([0, 2, 2, 2, 3]),
                intrabar_high=pd.Series([1000., 103., 102., 106., 130.]),
                intrabar_low=pd.Series([-1000., 98., 96., 95., 95.]))
    result = outcomes(bars, side=pd.Series([1, 0, 0, 0, 0, 0], index=bars.index), tie_break="upper", **args)
    row = result.iloc[0]
    assert row.kind == "lower" and row.ambiguous
    assert row.intrabar_position == 2 and row.exit_position == row.label_position == 2
    assert row.mfe_r == 1. and row.mae_r == -1.
    assert calls == [(1, 4), (1, 4)]


def test_intrabar_double_touch_does_not_use_later_child_as_first_event():
    args = dict(intrabar_parent=pd.Series([2, 2]), intrabar_high=pd.Series([105., 105.]),
                intrabar_low=pd.Series([96., 98.]))
    row = outcomes(frame(), **args).iloc[0]
    assert row.ambiguous and row.kind == "ambiguous"
    assert pd.isna(row.intrabar_position) and pd.isna(row.label_position)
    assert np.isnan(row.gross_r)
    alternative = outcomes(frame(), tie_break="lower", **args).iloc[0]
    assert alternative.label == -1 and pd.isna(alternative.intrabar_position)
    args["intrabar_high"].iloc[0] = np.nan
    incomplete = outcomes(frame(), tie_break="lower", **args).iloc[0]
    assert incomplete.kind == "unavailable" and np.isnan(incomplete.label)


def test_intrabar_open_crossing_while_parent_open_was_within_bounds():
    row = outcomes(frame(), open_priority=True, intrabar_parent=pd.Series([2, 2]),
                   intrabar_open=pd.Series([101., 105.]), intrabar_high=pd.Series([102., np.nan]),
                   intrabar_low=pd.Series([99., np.nan])).iloc[0]
    assert row.kind == "upper" and row.at_open and row.ambiguous
    assert row.exit_price == 105. and row.intrabar_position == 1
    assert row.mae_r == -1 / 3 and row.mfe_r == 5 / 3


def test_realized_result_ignores_values_after_its_label_position():
    bars = frame()
    mutated = bars.copy()
    mutated.iloc[3:] = -500.
    a = outcomes(bars, tie_break="upper")
    b = outcomes(mutated, tie_break="upper")
    assert_frame_equal(a.iloc[:1], b.iloc[:1], check_exact=True)


@pytest.mark.parametrize("options", [
    {"entry_delay": True}, {"entry_delay": -1}, {"horizon": 0}, {"horizon": 1.2},
    {"upper_distance": 0.}, {"lower_distance": np.inf}, {"distance_unit": "bps"},
    {"side": 2}, {"tie_break": "closest_to_open", "open": None},
    {"intrabar_parent": pd.Series([1.5]), "intrabar_high": pd.Series([1.]), "intrabar_low": pd.Series([1.])},
    {"intrabar_parent": pd.Series([2, 1]), "intrabar_high": pd.Series([1., 1.]), "intrabar_low": pd.Series([1., 1.])},
])
def test_rejects_invalid_parameters(options):
    with pytest.raises(ValueError):
        outcomes(frame(), **options)


def test_empty_missing_parameters_and_misalignment():
    bars = frame()
    assert outcomes(bars.iloc[:0]).empty
    with pytest.raises(ValueError, match="identical index"):
        outcomes(bars, upper_distance=pd.Series(np.ones(len(bars))))
    distances = pd.Series([np.nan, 2., 2., 2., 2., 2.], index=bars.index)
    assert outcomes(bars, upper_distance=distances).kind.iloc[0] == "unavailable_distance"


def test_public_result_matches_independent_fixed_price_oracle():
    for entry_at, side, gap in product(("open", "close"), (-1, 1), (False, True)):
        bars = pd.DataFrame({"open": [100., 100., 103. if gap else 100., 100.],
                             "high": [100., 100., 104., 101.], "low": [100., 100., 99., 99.],
                             "close": [100., 100., 101., 100.]})
        row = outcomes(bars, entry_at=entry_at, entry_delay=int(entry_at == "open"),
                       horizon=2, upper_distance=2., lower_distance=2.,
                       side=side, open_priority=True).iloc[0]
        assert row.exit_price == (103. if gap else 102.)
        assert row.side_label == side and row.exit_position == 2
        assert row.gross_r == side * (1.5 if gap else 1.)
