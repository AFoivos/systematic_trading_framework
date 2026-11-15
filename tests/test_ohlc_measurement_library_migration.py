"""Per-bar OHLC measurements: independent values, domains, ownership and timing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features
from systematic_trading.features import volatility


def bars():
    return [pd.Series(x, index=pd.Index([3, 1, 1], name="row"), dtype=float)
            for x in ([2., 4., 8.], [8., 16., 32.], [1., 2., 4.], [4., 8., 16.])]


def test_independent_log_two_values_and_per_bar_units():
    result = features.ohlc_variance_components(*bars())
    log2 = np.log(2.)
    expected = pd.DataFrame({"close_to_close_variance": [np.nan, log2**2, log2**2],
                             "parkinson_variance": [9*log2/4]*3,
                             "rogers_satchell_variance": [4*log2**2]*3,
                             "log_range": [3*log2]*3}, index=bars()[0].index)
    assert_frame_equal(result, expected, rtol=1e-14, atol=1e-14)
    assert all(x == np.dtype("float64") for x in result.dtypes)


@pytest.mark.parametrize("field", range(4))
@pytest.mark.parametrize("bad", [np.nan, 0., -1., np.inf, -np.inf])
def test_only_components_requiring_invalid_endpoints_are_missing(field, bad):
    values = bars()
    values[field].iloc[1] = bad
    result = features.ohlc_variance_components(*values)
    assert pd.isna(result.rogers_satchell_variance.iloc[1])
    if field == 0:
        assert result.close_to_close_variance.iloc[1] > 0.
        assert result.parkinson_variance.iloc[1] > 0.
    if field in [1, 2]:
        assert pd.isna(result.parkinson_variance.iloc[1])
        assert result.close_to_close_variance.iloc[1] > 0.
    if field == 3:
        assert result.close_to_close_variance.iloc[1:3].isna().all()
        assert result.parkinson_variance.iloc[1] > 0.


def test_raw_negative_rs_is_not_a_bar_repair_policy():
    data = [pd.Series([x]) for x in [1., 2., 2., 4.]]
    raw = features.ohlc_variance_components(*data)
    assert raw.rogers_satchell_variance.iloc[0] < 0.
    clipped = features.ohlc_variance_components(*data, clip_negative_rs=True)
    assert clipped.rogers_satchell_variance.iloc[0] == 0.
    assert_frame_equal(raw.drop(columns="rogers_satchell_variance"), clipped.drop(columns="rogers_satchell_variance"))


def test_supplied_intermediates_are_reused_and_prices_are_not_changed(monkeypatch):
    values = bars()
    before = [s.copy(deep=True) for s in values]
    original = volatility._log_price_ratio_values
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(volatility, "_log_price_ratio_values", counted)
    ordinary = features.ohlc_variance_components(*values)
    assert len(calls) == 6
    calls.clear()
    supplied_return = pd.Series([np.nan, .125, .25], index=values[0].index)
    supplied_range = pd.Series([.5, .75, 1.], index=values[0].index)
    result = features.ohlc_variance_components(*values, close_log_returns=supplied_return, log_range=supplied_range)
    assert len(calls) == 4
    np.testing.assert_allclose(result.close_to_close_variance, [np.nan, .125**2, .25**2], equal_nan=True)
    assert_series_equal(result.log_range, supplied_range.rename("log_range"))
    for actual, old in zip(values, before):assert_series_equal(actual, old, check_exact=True)
    assert not result.log_range.equals(ordinary.log_range)


def test_shape_alignment_empty_and_domain_checks():
    values = bars()
    result = features.ohlc_variance_components(*(x.iloc[:0] for x in values))
    assert result.empty and list(result) == ["close_to_close_variance", "parkinson_variance", "rogers_satchell_variance", "log_range"]
    with pytest.raises(ValueError):
        features.ohlc_variance_components(*values, log_range=pd.Series([1., 2., 3.]))
    with pytest.raises(ValueError):
        features.ohlc_variance_components(*values, clip_negative_rs=1)
    with pytest.raises(TypeError):
        features.ohlc_variance_components(values[0].to_numpy(), *values[1:])
    invalid = values[0].astype(object)
    invalid.iloc[0] = "not numeric"
    with pytest.raises((ValueError, TypeError)):
        features.ohlc_variance_components(invalid, *values[1:])


def test_future_changes_and_missing_time_labels_do_not_change_prefix():
    index = pd.DatetimeIndex(["2025-01-03", "2025-01-01", None], tz="UTC").as_unit("s")
    values = bars()
    for s in values:s.index = index
    expected = features.ohlc_variance_components(*values)
    assert expected.index.equals(index) and expected.index.unit == "s"
    changed = [s.copy() for s in values]
    for s in changed:s.iloc[2] *= 10.
    assert_frame_equal(expected.iloc[:2], features.ohlc_variance_components(*changed).iloc[:2], check_exact=True)
    assert_frame_equal(expected.iloc[:2], features.ohlc_variance_components(*(s.iloc[:2] for s in values)), check_exact=True)
