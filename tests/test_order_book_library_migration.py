"""Independent depth and microprice contracts on supplied observations."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from systematic_trading.features import book_depth, microprice


COLUMNS = ["bid_depth", "ask_depth", "signed_depth", "total_depth", "bid_share", "imbalance"]


def sizes():
    index = pd.DatetimeIndex(["2025-01-06 10:02", "2025-01-06 10:00", "2025-01-06 10:02"],
                             tz="UTC", name="observation").as_unit("s")
    bids = pd.DataFrame([[2., 1.], [3., 4.], [0., 0.]], index=index, columns=["nearest", "next"])
    asks = pd.DataFrame([[3., 4.], [1., 2.], [0., 0.]], index=index, columns=["a", "b"])
    return bids, asks


@pytest.mark.parametrize("levels,expected", [
    (None, [[3., 7., -4., 10., .3, -.4], [7., 3., 4., 10., .7, .4], [0., 0., 0., 0., np.nan, np.nan]]),
    (1, [[2., 3., -1., 5., .4, -.2], [3., 1., 2., 4., .75, .5], [0., 0., 0., 0., np.nan, np.nan]]),
    (20, [[3., 7., -4., 10., .3, -.4], [7., 3., 4., 10., .7, .4], [0., 0., 0., 0., np.nan, np.nan]]),
])
def test_depth_frozen_values_keep_shape_precision_index_and_distinct_ratios(levels, expected):
    bids, asks = sizes()
    before = bids.copy(deep=True), asks.copy(deep=True)
    actual = book_depth(bids, asks, levels=levels)
    expected = pd.DataFrame(expected, index=bids.index, columns=COLUMNS, dtype="float64")
    assert_frame_equal(actual, expected, check_exact=True)
    assert_frame_equal(bids, before[0], check_exact=True)
    assert_frame_equal(asks, before[1], check_exact=True)
    assert_index_equal(actual.index, bids.index)
    actual.iloc[0, 0] = -999.
    assert_frame_equal(bids, before[0], check_exact=True)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, -1.])
def test_invalid_selected_size_propagates_without_skipping_or_clipping(bad):
    bids, asks = sizes()
    bids.iloc[0, 1] = bad
    result = book_depth(bids, asks)
    assert result.loc[:, ["bid_depth", "signed_depth", "total_depth", "bid_share", "imbalance"]].iloc[0].isna().all()
    assert result.ask_depth.iloc[0] == 7.
    selected = book_depth(bids, asks, levels=1)
    assert selected.bid_depth.iloc[0] == 2.
    assert selected.total_depth.iloc[0] == 5.


@pytest.mark.parametrize("bid_columns,ask_columns", [(0, 0), (0, 2), (2, 0), (1, 2)])
def test_independent_side_widths_and_empty_sides(bid_columns, ask_columns):
    bids, asks = sizes()
    result = book_depth(bids.iloc[:, :bid_columns], asks.iloc[:, :ask_columns])
    assert result.shape == (3, 6)
    if bid_columns == 0:
        assert result.bid_depth.eq(0.).all()
    if ask_columns == 0:
        assert result.ask_depth.eq(0.).all()
    if bid_columns == 0 and ask_columns:
        np.testing.assert_array_equal(result.bid_share.iloc[:2], [0., 0.])
        np.testing.assert_array_equal(result.imbalance.iloc[:2], [-1., -1.])
    if ask_columns == 0 and bid_columns:
        np.testing.assert_array_equal(result.bid_share.iloc[:2], [1., 1.])
        np.testing.assert_array_equal(result.imbalance.iloc[:2], [1., 1.])
    assert result[["bid_share", "imbalance"]].iloc[-1].isna().all()


def test_empty_observations_have_stable_float64_outputs():
    bids, asks = sizes()
    actual = book_depth(bids.iloc[:0], asks.iloc[:0])
    assert actual.shape == (0, 6)
    assert actual.columns.tolist() == COLUMNS
    assert (actual.dtypes == "float64").all()
    assert_index_equal(actual.index, bids.index[:0])


@pytest.mark.parametrize("levels", [0, -1, True, False, 1.5, "2", np.nan])
def test_invalid_levels_are_rejected(levels):
    bids, asks = sizes()
    with pytest.raises(ValueError):
        book_depth(bids, asks, levels=levels)


def test_depth_uses_supplied_level_order_without_sorting_labels():
    index = pd.Index([4], name="row")
    bids = pd.DataFrame([[2., 100.]], index=index, columns=["z", "a"])
    asks = pd.DataFrame([[3., 200.]], index=index, columns=[99, -1])
    result = book_depth(bids, asks, levels=np.int64(1))
    assert result.bid_depth.iloc[0] == 2.
    assert result.ask_depth.iloc[0] == 3.
    assert result.bid_share.iloc[0] == .4


def test_depth_inputs_require_frames_and_identical_row_indices():
    bids, asks = sizes()
    with pytest.raises(TypeError):
        book_depth(bids.to_numpy(), asks)
    with pytest.raises(ValueError, match="identical indices"):
        book_depth(bids, asks.iloc[::-1].reset_index(drop=True))
    invalid = bids.astype(object)
    invalid.iloc[0, 0] = "not a size"
    with pytest.raises((TypeError, ValueError)):
        book_depth(invalid, asks)


def quotes():
    bids, asks = sizes()
    return (pd.Series([100., 100., 100.], index=bids.index),
            pd.Series([101., 101., 101.], index=bids.index), bids.nearest, asks.a)


def test_microprice_frozen_values_and_reused_top_level_depth():
    bid, ask, bid_size, ask_size = quotes()
    before = [x.copy(deep=True) for x in (bid, ask, bid_size, ask_size)]
    actual = microprice(bid, ask, bid_size, ask_size)
    expected = pd.Series([100.4, 100.75, np.nan], index=bid.index, name="microprice")
    assert_series_equal(actual, expected, check_exact=True)
    bids, asks = sizes()
    depth = book_depth(bids, asks, levels=1)
    assert_series_equal(microprice(bid, ask, bid_size, ask_size, total_size=depth.total_depth), expected,
                        check_exact=True)
    for original, frozen in zip((bid, ask, bid_size, ask_size), before):
        assert_series_equal(original, frozen, check_exact=True)
    assert actual.dtype == np.dtype("float64")


@pytest.mark.parametrize("field", [0, 1, 2, 3])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_microprice_requires_finite_inputs_even_with_supplied_total(field, bad):
    values = list(quotes())
    values[field] = values[field].copy()
    values[field].iloc[0] = bad
    total = pd.Series(5., index=values[0].index)
    assert pd.isna(microprice(*values).iloc[0])
    assert pd.isna(microprice(*values, total_size=total).iloc[0])


@pytest.mark.parametrize("field", [2, 3])
def test_microprice_rejects_negative_size_per_row(field):
    values = list(quotes())
    values[field] = values[field].copy()
    values[field].iloc[0] = -1.
    assert pd.isna(microprice(*values).iloc[0])


@pytest.mark.parametrize("total", [0., -1., np.nan, np.inf, -np.inf])
def test_explicit_total_domain(total):
    values = quotes()
    assert microprice(*values, total_size=pd.Series(total, index=values[0].index)).isna().all()


def test_explicit_total_is_used_as_supplied_without_recalculation():
    values = quotes()
    total = pd.Series(10., index=values[0].index)
    actual = microprice(*values, total_size=total)
    np.testing.assert_array_equal(actual, [50.2, 40.3, 0.])
    total.iloc[0] = 5.
    assert pd.isna(microprice(*values, total_size=total, eps=5.).iloc[0])
    assert microprice(*values, eps=4.).iloc[0] == 100.4


@pytest.mark.parametrize("eps", [-1., np.inf, np.nan, True, "0"])
def test_invalid_eps_is_rejected(eps):
    with pytest.raises(ValueError):
        microprice(*quotes(), eps=eps)


def test_microprice_does_not_repair_finite_crossed_or_negative_prices():
    values = [pd.Series([101., -2.]), pd.Series([100., -1.]), pd.Series([2., 2.]), pd.Series([3., 3.])]
    np.testing.assert_array_equal(microprice(*values), [100.6, -1.6])


def test_microprice_index_type_and_empty_contract():
    values = quotes()
    empty = microprice(*(x.iloc[:0] for x in values))
    assert empty.dtype == np.dtype("float64")
    assert_index_equal(empty.index, values[0].index[:0])
    with pytest.raises(TypeError):
        microprice(list(values[0]), *values[1:])
    with pytest.raises(ValueError, match="identical indices"):
        microprice(*values, total_size=pd.Series([5., 4., 0.]))


def test_nonfinite_arithmetic_results_and_dependent_ratios_are_unavailable():
    with np.errstate(over="ignore", invalid="ignore"):
        bid = pd.DataFrame([[1e308, 1e308], [1e308, 0.]])
        ask = pd.DataFrame([[1., 0.], [1e308, 0.]])
        depth = book_depth(bid, ask)
        assert pd.isna(depth.bid_depth.iloc[0])
        assert depth.ask_depth.iloc[0] == 1.
        assert depth[["total_depth", "bid_share", "imbalance"]].isna().all().all()
        value = pd.Series([1e308])
        assert microprice(value, value, value, value).isna().all()


def test_future_rows_cannot_change_depth_or_microprice_prefix():
    bids, asks = sizes()
    old = book_depth(bids, asks)
    modified_bids, modified_asks = bids.copy(), asks.copy()
    modified_bids.iloc[-1] = 999.
    modified_asks.iloc[-1] = 1.
    assert_frame_equal(old.iloc[:2], book_depth(modified_bids, modified_asks).iloc[:2], check_exact=True)
    values = quotes()
    changed = [value.copy() for value in values]
    for value in changed:
        value.iloc[-1] = 10000.
    assert_series_equal(microprice(*values).iloc[:2], microprice(*changed).iloc[:2], check_exact=True)


def test_total_size_is_computed_once_or_reused_without_computation(monkeypatch):
    from systematic_trading.features import flow
    original = flow._total_flow_values
    calls = []
    def counted(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(flow, "_total_flow_values", counted)
    bids, asks = sizes()
    depth = book_depth(bids, asks, levels=1)
    assert len(calls) == 1
    microprice(*quotes(), total_size=depth.total_depth)
    assert len(calls) == 1
    microprice(*quotes())
    assert len(calls) == 2


def test_each_selected_depth_side_is_aggregated_once_per_observation(monkeypatch):
    from systematic_trading.features import order_book
    original = order_book._depth_sum_values
    rows = []
    def counted(values):
        values = tuple(values)
        rows.append(values)
        return original(values)
    monkeypatch.setattr(order_book, "_depth_sum_values", counted)
    bids, asks = sizes()
    result = book_depth(bids, asks, levels=1)
    assert rows == [(2.,), (3.,), (0.,), (3.,), (1.,), (0.,)]
    np.testing.assert_allclose(result.bid_share.iloc[:2], [.4, .75], rtol=0, atol=0)
