"""Independent confirmed-pivot examples and explicit information availability."""
from __future__ import annotations

import ast
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features
from systematic_trading.features import extrema


def test_pivots_are_emitted_at_confirmation_time_with_full_precision_prices():
    prices = pd.Series([1., 2., 5., 3., 2., 1., 4., 2.], name="price")
    result = features.confirmed_extrema(prices, left_bars=1, right_bars=2)
    np.testing.assert_array_equal(result.high_event, [0, 0, 0, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(result.low_event, [0, 0, 0, 0, 0, 0, 0, 1])
    assert result.high_price.iloc[4] == 5
    assert result.low_price.iloc[7] == 1
    assert result.high_price.iloc[:4].isna().all()
    assert result.high_event.dtype == np.dtype("int8")
    assert result.high_price.dtype == np.dtype("float64")
    assert list(result) == ["high_event", "low_event", "high_price", "low_price"]


def test_strict_ties_and_missing_comparisons_have_explicit_behavior():
    values = pd.Series([2.]*8)
    strict = features.confirmed_extrema(values, left_bars=1, right_bars=2)
    assert strict[["high_event", "low_event"]].eq(0).all().all()
    ties = features.confirmed_extrema(values, left_bars=1, right_bars=2, strict=False)
    assert ties[["high_event", "low_event"]].iloc[3:].eq(1).all().all()
    values.iloc[2] = np.nan
    missing = features.confirmed_extrema(values, left_bars=1, right_bars=2, strict=False)
    assert missing[["high_event", "low_event"]].iloc[2:6].eq(0).all().all()


@pytest.mark.parametrize("left,right,strict", [(1, 1, True), (3, 2, True), (3, 2, False)])
def test_confirmed_pivots_are_prefix_invariant_at_every_cutoff(left, right, strict):
    idx = pd.date_range("2025-01-01", periods=96, freq="15min", tz="UTC").as_unit("s")
    high = pd.Series(100+np.sin(np.arange(96)/3), index=idx)
    low = high-1
    before_high, before_low = high.copy(deep=True), low.copy(deep=True)
    kwargs = dict(left_bars=left, right_bars=right, strict=strict)
    full = features.confirmed_extrema(high, low, **kwargs)
    for cutoff in [0, 1, 3, 10, 40, 80]:
        prefix = features.confirmed_extrema(high.iloc[:cutoff], low.iloc[:cutoff], **kwargs)
        assert_frame_equal(prefix, full.iloc[:cutoff], check_exact=True)
    assert_series_equal(high, before_high)
    assert_series_equal(low, before_low)


def test_extrema_only_use_nonnegative_positional_shifts():
    tree = ast.parse(Path(extrema.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
            assert not isinstance(node.args[0], ast.UnaryOp)


def test_extrema_reject_incompatible_arguments_without_aligning_data():
    prices = pd.Series([1., 2., 3.])
    with pytest.raises(ValueError):
        features.confirmed_extrema(prices, prices.iloc[::-1])
    for kwargs in [{"left_bars": 0}, {"right_bars": True}, {"strict": 1}]:
        with pytest.raises((ValueError, TypeError)):
            features.confirmed_extrema(prices, **kwargs)
