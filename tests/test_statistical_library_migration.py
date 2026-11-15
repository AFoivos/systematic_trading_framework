"""Numerical values frozen from the pre-batch implementation, plus causal contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features

POSITIONS = [0, 1, 2, 7, 15, 31, 95, 127, 191]
CASES = {'hurst_exponent': {'kwargs': {'window': 16},
                    'inputs': ['close'],
                    'columns': None,
                    'dtype': 'float64',
                    'finite': [177],
                    'values': [[None],
                               [None],
                               [None],
                               [None],
                               [0.6582025528366874],
                               [0.47641138947560085],
                               [0.25768969190125596],
                               [0.6642598357625018],
                               [0.6574302920613214]]},
 'katz_fractal_dimension': {'kwargs': {'window': 16},
                            'inputs': ['close'],
                            'columns': None,
                            'dtype': 'float64',
                            'finite': [177],
                            'values': [[None],
                                       [None],
                                       [None],
                                       [None],
                                       [1.0228974953101744],
                                       [1.0091263041426173],
                                       [1.0068077087004386],
                                       [1.0244317073108267],
                                       [1.0227119590151046]]},
 'shannon_entropy': {'kwargs': {'window': 16},
                     'inputs': ['close'],
                     'columns': None,
                     'dtype': 'float64',
                     'finite': [177],
                     'values': [[None],
                                [None],
                                [None],
                                [None],
                                [0.8654612375339458],
                                [0.8586028715829845],
                                [0.8351768584689282],
                                [0.9030899869919434],
                                [0.9030899869919434]]},
 'permutation_entropy': {'kwargs': {'window': 16},
                         'inputs': ['close'],
                         'columns': None,
                         'dtype': 'float64',
                         'finite': [177],
                         'values': [[None],
                                    [None],
                                    [None],
                                    [None],
                                    [0.48890812672561673],
                                    [0.36610702697676334],
                                    [0.421371713724555],
                                    [0.501297944913959],
                                    [0.48890812672561673]]},
 'zscore_momentum': {'kwargs': {'window': 16},
                     'inputs': ['close'],
                     'columns': None,
                     'dtype': 'float64',
                     'finite': [177],
                     'values': [[None],
                                [None],
                                [None],
                                [None],
                                [-2.015056055085725],
                                [1.6160748629009158],
                                [-1.3275061981584166],
                                [1.914070075176984],
                                [-2.0268929357857215]]},
 'rolling_autocorrelation': {'kwargs': {'window': 16},
                             'inputs': ['close'],
                             'columns': None,
                             'dtype': 'float32',
                             'finite': [176],
                             'values': [[None],
                                        [None],
                                        [None],
                                        [None],
                                        [None],
                                        [0.9867862462997437],
                                        [0.9872722625732422],
                                        [0.9088400602340698],
                                        [0.9136850833892822]]},
 'path_efficiency': {'kwargs': {'window': 16},
                     'inputs': ['close'],
                     'columns': None,
                     'dtype': 'float32',
                     'finite': [176],
                     'values': [[None],
                                [None],
                                [None],
                                [None],
                                [None],
                                [0.6854883432388306],
                                [0.7518784403800964],
                                [0.004457418341189623],
                                [0.07103101164102554]]},
 'rolling_extrema': {'kwargs': {'window': 16},
                     'inputs': ['high', 'low'],
                     'columns': None,
                     'dtype': 'int8',
                     'finite': [192],
                     'values': [[0.0], [0.0], [0.0], [0.0], [0.0], [1.0], [0.0], [0.0], [-1.0]]}}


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


def test_entropy_units_sign_mode_and_stable_ties():
    values = pd.Series([1., 1., 2., 2.])
    np.testing.assert_allclose(features.shannon_entropy(values, window=4, bins=2,
        normalize=False).iloc[-1], np.log(2))
    assert features.shannon_entropy(values, window=4, bins=2).iloc[-1] == 1
    assert features.permutation_entropy(pd.Series([1., 1., 1., 1.]), window=4).iloc[-1] == 0
    pattern = pd.Series([1., 3., 2., 4.])
    expected = -(2/3*np.log(2/3) + 1/3*np.log(1/3))
    np.testing.assert_allclose(features.permutation_entropy(pattern, window=4,
        order=2, normalize=False).iloc[-1], expected)
    signed = pd.Series([-2., -1., 1., 2.])
    np.testing.assert_allclose(features.shannon_entropy(signed, window=4, bins=2,
        value_mode="sign", normalize=False).iloc[-1], np.log(2))


def test_path_efficiency_endpoint_and_flat_path_conventions():
    prices = pd.Series([1., 3., 2., 4.])
    out = features.path_efficiency(prices, window=3, use_log_prices=False)
    np.testing.assert_allclose(out.iloc[-1], .6, rtol=1e-7)
    assert out.dtype == np.dtype("float32")
    assert out.iloc[:3].isna().all()
    assert features.path_efficiency(pd.Series([2.]*8), window=3).isna().all()
    prices.iloc[1] = np.nan
    assert pd.isna(features.path_efficiency(prices, window=3).iloc[-1])
    assert features.path_efficiency(prices, window=3, min_periods=1).iloc[:3].isna().all()


def test_extrema_previous_window_ties_and_ambiguous_bars():
    high = pd.Series([2., 2., 3., 4., 5.])
    low = pd.Series([1., 1., 0., 1., 2.])
    np.testing.assert_array_equal(features.rolling_extrema(high, low, window=2), [0, 0, 0, 1, 1])
    flat = pd.Series([2.]*5)
    np.testing.assert_array_equal(features.rolling_extrema(flat, window=2, strict=False), [0]*5)
    rising = pd.Series([1., 2., 3., 4.])
    np.testing.assert_array_equal(features.rolling_extrema(rising, window=2), [0, 0, 1, 1])


def test_autocorrelation_cleaning_and_geometric_dimension():
    prices = pd.Series(np.arange(20, dtype=float))
    np.testing.assert_allclose(features.rolling_autocorrelation(prices, window=4).iloc[4:], 1)
    assert features.rolling_autocorrelation(pd.Series([2.]*20), window=4).isna().all()
    np.testing.assert_allclose(features.katz_fractal_dimension(prices, window=4).iloc[3:], 1)
    assert features.hurst_exponent(prices, window=4, min_lag=1, max_lag=2).isna().all()
    noisy = pd.Series([1., 2., np.inf, 4., 5., 6.])
    assert features.rolling_autocorrelation(noisy, window=3).iloc[:5].isna().all()


@pytest.mark.parametrize("name,kwargs", [
    ("hurst_exponent", {"window": 0}), ("hurst_exponent", {"window": 8, "max_lag": 8}),
    ("katz_fractal_dimension", {"window": True}), ("zscore_momentum", {"window": 1}),
    ("shannon_entropy", {"bins": 1}), ("shannon_entropy", {"value_mode": "unknown"}),
    ("permutation_entropy", {"order": 1}), ("permutation_entropy", {"window": 2, "order": 3}),
    ("rolling_autocorrelation", {"window": 4, "lag": 0}),
    ("path_efficiency", {"window": 3, "eps": -1}),
    ("path_efficiency", {"window": 3, "min_periods": 4}),
    ("rolling_extrema", {"window": 0}),
])
def test_invalid_statistical_parameters(name, kwargs):
    with pytest.raises((ValueError, TypeError)):
        getattr(features, name)(pd.Series([1., 2., 3.]), **kwargs)


def test_efficiency_variants_share_full_precision_path_kernel(monkeypatch):
    from systematic_trading.features import efficiency
    owner = efficiency._path_efficiency_components
    policies = []
    def counted(*args, **kwargs):
        policies.append(kwargs["denominator_policy"])
        return owner(*args, **kwargs)
    from systematic_trading.features import statistics
    monkeypatch.setattr(efficiency, "_path_efficiency_components", counted)
    monkeypatch.setattr(statistics, "_path_efficiency_components", counted)
    prices = pd.Series([100., 110., 100., 110.])
    floor = features.efficiency_ratio(prices, window=3)
    masked = features.path_efficiency(prices, window=3, use_log_prices=False)
    assert floor.dtype == np.dtype("float64")
    assert masked.dtype == np.dtype("float32")
    assert floor.iloc[-1] == 1/3
    assert masked.iloc[-1] == np.float32(1/3)
    assert policies == ["floor", "mask"]


def test_efficiency_flat_path_profiles_keep_their_distinct_contracts():
    prices = pd.Series([2.] * 6)
    assert features.efficiency_ratio(prices, window=3).iloc[3:].eq(0.).all()
    assert features.path_efficiency(prices, window=3, use_log_prices=False).isna().all()
