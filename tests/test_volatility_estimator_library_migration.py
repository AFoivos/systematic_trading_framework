"""Numerical values frozen from the pre-batch implementation, plus causal contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features

POSITIONS = [0, 1, 2, 7, 15, 31, 95, 127, 191]
CASES = {'parkinson_volatility': {'kwargs': {'window': 16},
                          'inputs': ['high', 'low'],
                          'columns': None,
                          'dtype': 'float64',
                          'finite': [177],
                          'values': [[None],
                                     [None],
                                     [None],
                                     [None],
                                     [0.01189186083253381],
                                     [0.012002921730490461],
                                     [0.011796354623263509],
                                     [0.01183796194364565],
                                     [0.011491889748929222]]},
 'garman_klass_volatility': {'kwargs': {'window': 16},
                             'inputs': ['open', 'high', 'low', 'close'],
                             'columns': None,
                             'dtype': 'float64',
                             'finite': [177],
                             'values': [[None],
                                        [None],
                                        [None],
                                        [None],
                                        [0.013988082024307496],
                                        [0.01411872017368337],
                                        [0.013875740473270596],
                                        [0.01392468211543101],
                                        [0.013517606104127496]]},
 'yang_zhang_volatility': {'kwargs': {'window': 16},
                           'inputs': ['open', 'high', 'low', 'close'],
                           'columns': None,
                           'dtype': 'float64',
                           'finite': [176],
                           'values': [[None],
                                      [None],
                                      [None],
                                      [None],
                                      [None],
                                      [0.013426438835795853],
                                      [0.013116296198329323],
                                      [0.01351839427342308],
                                      [0.013121761372941599]]},
 'volatility_of_volatility': {'kwargs': {'window': 16},
                              'inputs': ['vol'],
                              'columns': None,
                              'dtype': 'float64',
                              'finite': [177],
                              'values': [[None],
                                         [None],
                                         [None],
                                         [None],
                                         [0.0015911769015462742],
                                         [0.0015754788261908724],
                                         [0.0017245548344192521],
                                         [0.0018994431736254055],
                                         [0.00234110952264304]]},
 'trend_slope_volatility': {'kwargs': {'window': 16},
                            'inputs': ['close', 'vol'],
                            'columns': ['slope', 'volatility', 'ratio'],
                            'dtype': 'float64',
                            'finite': [177, 192, 177],
                            'values': [[None, 0.02, None],
                                       [None, 0.020993346653975307, None],
                                       [None, 0.021947091711543253, None],
                                       [None, 0.0249272486499423, None],
                                       [-0.07818392823029814,
                                        0.020705600040299338,
                                        -0.038080866761380255],
                                       [0.32085915787372726, 0.01958455298591252, 0.15966674977054954],
                                       [-0.3055809306466005, 0.020749386048314764, -0.1473676808026429],
                                       [0.02978954696196079, 0.021320442606922348, 0.01353959614695999],
                                       [-0.08370463078346527,
                                        0.022401023902191296,
                                        -0.036402490761533235]]}}


def observations() -> dict[str, pd.Series]:
    t = np.arange(192, dtype=float)
    index = pd.date_range("2025-01-01", periods=192, freq="15min", tz="UTC")
    close = pd.Series(100 + .02*t + 2*np.sin(t/4), index=index, name="close")
    return {"close": close, "open": (close+.1).rename("open"),
            "high": (close+1).rename("high"), "low": (close-1).rename("low"),
            "vol": pd.Series(.02+.005*np.sin(t/5), index=index, name="vol")}


def evaluate(name, data):
    case = CASES[name]
    return getattr(features, name)(*(data[key] for key in case["inputs"]), **case["kwargs"])


def equal(actual, expected):
    if isinstance(actual, pd.DataFrame):
        assert_frame_equal(actual, expected, check_exact=True)
    else:
        assert_series_equal(actual, expected, check_exact=True)


@pytest.mark.parametrize("name", CASES)
def test_frozen_pre_migration_values_and_result_contract(name):
    data = observations()
    result = evaluate(name, data)
    case = CASES[name]
    assert result.index.equals(data["close"].index)
    if case["columns"] is None:
        assert isinstance(result, pd.Series)
        assert result.name == ("close" if name == "rolling_autocorrelation" else name)
        frame = result.to_frame()
    else:
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == case["columns"]
        frame = result
    assert all(str(dtype) == case["dtype"] for dtype in frame.dtypes)
    assert frame.notna().sum().tolist() == case["finite"]
    expected = np.array([[np.nan if x is None else x for x in row] for row in case["values"]])
    np.testing.assert_allclose(frame.iloc[POSITIONS].to_numpy(), expected,
                               rtol=2e-12, atol=2e-12, equal_nan=True)


@pytest.mark.parametrize("name", CASES)
def test_future_changes_cannot_change_prefix_or_mutate_inputs(name):
    data = observations()
    for item in data.values():
        item.iloc[40] = np.nan
    before = {key: item.copy(deep=True) for key, item in data.items()}
    full = evaluate(name, data)
    prefix = evaluate(name, {key: item.iloc[:128] for key, item in data.items()})
    equal(full.iloc[:128], prefix)
    modified = {key: item.copy(deep=True) for key, item in data.items()}
    for item in modified.values():
        item.iloc[128:] *= 10
    equal(evaluate(name, modified).iloc[:128], full.iloc[:128])
    for key in data:
        assert_series_equal(data[key], before[key], check_exact=True)


@pytest.mark.parametrize("name", CASES)
def test_empty_and_short_series_retain_index_and_schema(name):
    data = observations()
    full = evaluate(name, data)
    for length in (0, 1, 3):
        short = evaluate(name, {key: item.iloc[:length] for key, item in data.items()})
        equal(short, full.iloc[:length])


def test_range_estimators_units_and_nonpositive_inputs():
    open_ = pd.Series([100.]*8)
    high, low, close = open_*1.1, open_*.9, open_*1.02
    log_hl, log_co = np.log(1.1/.9), np.log(1.02)
    np.testing.assert_allclose(features.parkinson_volatility(high, low, window=3).iloc[2:],
                               log_hl/np.sqrt(4*np.log(2)))
    expected = np.sqrt(.5*log_hl**2-(2*np.log(2)-1)*log_co**2)
    np.testing.assert_allclose(features.garman_klass_volatility(open_, high, low, close,
                                                               window=3).iloc[2:], expected)
    bad = low.copy(); bad.iloc[3] = 0
    assert features.parkinson_volatility(high, bad, window=3).iloc[3:6].isna().all()
    assert features.yang_zhang_volatility(open_, high, low, close, window=3).iloc[:3].isna().all()


def test_yang_zhang_previous_close_and_sample_variance():
    o = pd.Series([10., 12., 11., 13., 14., 12.])
    c = o+pd.Series([.2, -.3, .4, -.1, .5, -.2])
    h, l = np.maximum(o, c)+1, np.minimum(o, c)-1
    actual = features.yang_zhang_volatility(o, h, l, c, window=3).iloc[-1]
    overnight = np.log(o.iloc[-3:].to_numpy()/c.shift().iloc[-3:].to_numpy())
    intraday = np.log(c.iloc[-3:].to_numpy()/o.iloc[-3:].to_numpy())
    rs = np.log(h/c)*np.log(h/o)+np.log(l/c)*np.log(l/o)
    k = .34/(1.34+4/2)
    expected = np.sqrt(overnight.var(ddof=1)+k*intraday.var(ddof=1)+(1-k)*rs.iloc[-3:].mean())
    np.testing.assert_allclose(actual, expected, rtol=1e-13)




def test_supplied_volatility_population_dispersion_and_explicit_annualization():
    p = pd.Series(np.arange(10, dtype=float)+100)
    vol = pd.Series([.02]*10)
    raw = features.trend_slope_volatility(p, vol, window=5)
    annual = features.trend_slope_volatility(p, vol, window=5, annualize=True, periods_per_year=252)
    np.testing.assert_allclose(raw.slope.iloc[4:], 1, atol=1e-11)
    np.testing.assert_allclose(raw.ratio.iloc[4:], 1/p.iloc[4:]/.02, atol=1e-11)
    np.testing.assert_allclose(annual.slope.iloc[4:], raw.slope.iloc[4:]*252)
    np.testing.assert_allclose(annual.volatility, vol*np.sqrt(252))
    values = pd.Series([1., 2., 3., 4.])
    np.testing.assert_allclose(features.volatility_of_volatility(values, window=3).iloc[2:],
                               np.sqrt(2/3))
    with pytest.raises(ValueError):
        features.trend_slope_volatility(p, vol, annualize=True)
    with pytest.raises(ValueError):
        features.trend_slope_volatility(p, vol.iloc[::-1])


@pytest.mark.parametrize("name,kwargs", [
    ("parkinson_volatility", {"window": 0}), ("garman_klass_volatility", {"window": True}),
    ("yang_zhang_volatility", {"window": 1}), ("volatility_of_volatility", {"window": 1}),
    ("trend_slope_volatility", {"window": 4}),
])
def test_invalid_volatility_parameters(name, kwargs):
    case = CASES[name]
    data = observations()
    with pytest.raises((ValueError, TypeError)):
        getattr(features, name)(*(data[key] for key in case["inputs"]), **kwargs)


def test_regime_policy_is_not_a_library_tool():
    assert "volatility_regime" not in features.__all__
    assert not hasattr(features, "volatility_regime")


def test_range_estimators_reuse_price_pair_owner_and_keep_aggregation_order(monkeypatch):
    from systematic_trading.features import volatility
    calls = []
    original = volatility._log_price_ratio_values
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(volatility, "_log_price_ratio_values", counted)
    data = observations()
    high, low = data["high"], data["low"]
    expected = np.sqrt(np.log(high/low).pow(2).rolling(16, min_periods=16).mean()/(4*np.log(2.)))
    result = features.parkinson_volatility(high, low, window=16)
    np.testing.assert_array_equal(result, expected)
    assert len(calls) == 1
    calls.clear()
    features.yang_zhang_volatility(data["open"], high, low, data["close"], window=16)
    assert len(calls) == 6
    calls.clear()
    features.garman_klass_volatility(data["open"], high, low, data["close"], window=16)
    assert len(calls) == 2
