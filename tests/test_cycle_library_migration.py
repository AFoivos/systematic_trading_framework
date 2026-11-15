"""Numerical values frozen from the pre-batch implementation, plus causal contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features

POSITIONS = [0, 1, 2, 7, 15, 31, 95, 127, 191]
CASES = {'autocorrelation_periodogram': {'kwargs': {'min_period': 2, 'max_period': 6, 'window': 16},
                                 'inputs': ['close'],
                                 'columns': ['period', 'power'],
                                 'dtype': 'float64',
                                 'finite': [177, 177],
                                 'values': [[None, None],
                                            [None, None],
                                            [None, None],
                                            [None, None],
                                            [2.145412258599261, 0.4371915005450271],
                                            [3.7707024425808213, 0.9307325644567914],
                                            [3.8110779760706444, 0.9310143145983982],
                                            [2.059890262276533, 0.34351974498072174],
                                            [2.1591634112528153, 0.4523715193995228]]},
 'center_of_gravity': {'kwargs': {'window': 16},
                       'inputs': ['close'],
                       'columns': None,
                       'dtype': 'float64',
                       'finite': [177],
                       'values': [[None],
                                  [None],
                                  [None],
                                  [None],
                                  [-8.516446362912712],
                                  [-8.431891066853186],
                                  [-8.563752916001455],
                                  [-8.493761965393578],
                                  [-8.517015603502282]]},
 'cyber_cycle': {'kwargs': {},
                 'inputs': ['close'],
                 'columns': None,
                 'dtype': 'float64',
                 'finite': [192],
                 'values': [[0.0],
                            [0.0],
                            [-0.007691189952414135],
                            [-0.13376508404790285],
                            [-2.849145577612943],
                            [0.9484184910674405],
                            [-1.6905772103784684],
                            [0.8902375277739314],
                            [-1.303130770334854]]},
 'decycler': {'kwargs': {},
              'inputs': ['close'],
              'columns': None,
              'dtype': 'float64',
              'finite': [192],
              'values': [[100.0],
                         [100.51480791850904],
                         [101.02745768788681],
                         [103.25576157303597],
                         [103.43482807380893],
                         [102.4871693682958],
                         [101.30618444519689],
                         [101.75083107179857],
                         [104.36272534311469]]},
 'decycler_oscillator': {'kwargs': {},
                         'inputs': ['close'],
                         'columns': None,
                         'dtype': 'float64',
                         'finite': [192],
                         'values': [[0.0],
                                    [0.0],
                                    [-0.0019246013817430462],
                                    [-0.24982671984188823],
                                    [-2.0883597776288214],
                                    [-0.5838403548482546],
                                    [-0.9102059826513204],
                                    [-0.0162822014179694],
                                    [-0.23625471861427372]]},
 'dominant_cycle_period': {'kwargs': {},
                           'inputs': ['close'],
                           'columns': None,
                           'dtype': 'float64',
                           'finite': [192],
                           'values': [[10.0],
                                      [10.0],
                                      [10.0],
                                      [10.0],
                                      [14.754110355150955],
                                      [24.425100184025794],
                                      [25.508276812093982],
                                      [25.11602731171699],
                                      [25.255921471258333]]},
 'dominant_cycle_phase': {'kwargs': {},
                          'inputs': ['close'],
                          'columns': None,
                          'dtype': 'float64',
                          'finite': [192],
                          'values': [[0.0],
                                     [0.0],
                                     [0.0],
                                     [90.0],
                                     [240.94923105956363],
                                     [18.361108932679713],
                                     [179.79556547995676],
                                     [78.67156355067878],
                                     [246.99571516209835]]},
 'even_better_sinewave': {'kwargs': {},
                          'inputs': ['close'],
                          'columns': None,
                          'dtype': 'float64',
                          'finite': [188],
                          'values': [[None],
                                     [None],
                                     [None],
                                     [0.99641964977625],
                                     [-0.9267504836094481],
                                     [0.9983580928323252],
                                     [-0.9998630088498426],
                                     [0.7594207248483114],
                                     [-0.8886595694497926]]},
 'fama': {'kwargs': {},
          'inputs': ['close'],
          'columns': None,
          'dtype': 'float64',
          'finite': [192],
          'values': [[100.0],
                     [100.06435098981363],
                     [100.20529512191808],
                     [101.37441652794102],
                     [101.5707142705116],
                     [101.30995881948343],
                     [101.23369689382467],
                     [101.55999617862628],
                     [102.74011220604646]]},
 'fisher_transform': {'kwargs': {'window': 16},
                      'inputs': ['close'],
                      'columns': None,
                      'dtype': 'float64',
                      'finite': [177],
                      'values': [[None],
                                 [None],
                                 [None],
                                 [None],
                                 [-0.34282825441539394],
                                 [2.3898390588125373],
                                 [-2.548212841552398],
                                 [-0.02218290906417686],
                                 [-0.3478679233015427]]},
 'frama': {'kwargs': {'window': 16},
           'inputs': ['close', 'high', 'low'],
           'columns': ['frama', 'alpha', 'dimension'],
           'dtype': 'float64',
           'finite': [192, 177, 177],
           'values': [[100.0, None, None],
                      [100.51480791850904, None, None],
                      [100.99885107720841, None, None],
                      [102.10797189374787, None, None],
                      [99.56998349596162, 0.02004489322618217, 1.8499523607842734],
                      [100.67252126723825, 0.23427845183504764, 1.315488023035805],
                      [101.26183192762971, 0.2099458002622061, 1.3393273642535106],
                      [101.46882535309591, 0.013805780788866406, 1.931014755823522],
                      [104.65668231024581, 0.021196037701455915, 1.837813264271095]]},
 'homodyne_discriminator': {'kwargs': {},
                            'inputs': ['close'],
                            'columns': None,
                            'dtype': 'float64',
                            'finite': [192],
                            'values': [[10.0],
                                       [10.0],
                                       [10.0],
                                       [10.0],
                                       [15.075353339710066],
                                       [25.364706015090555],
                                       [25.563657090819387],
                                       [24.951505095789333],
                                       [25.41403070699235]]},
 'instantaneous_trendline': {'kwargs': {},
                             'inputs': ['close'],
                             'columns': ['trendline', 'trigger'],
                             'dtype': 'float64',
                             'finite': [192, 190],
                             'values': [[100.0, None],
                                        [100.51480791850904, None],
                                        [100.50711672855662, 101.01423345711325],
                                        [102.17684859291109, 102.61691451132481],
                                        [101.89509318307348, 101.46796517063339],
                                        [101.42704607049161, 101.94624031295531],
                                        [101.29628552962275, 100.83561422096825],
                                        [101.75541454289714, 102.05196593279466],
                                        [104.36067191761394, 104.02038887882969]]},
 'inverse_fisher_transform': {'kwargs': {'window': 16},
                              'inputs': ['close'],
                              'columns': None,
                              'dtype': 'float64',
                              'finite': [177],
                              'values': [[None],
                                         [None],
                                         [None],
                                         [None],
                                         [-0.7615941559557649],
                                         [0.7615941559557649],
                                         [-0.749832451239913],
                                         [0.7615941559557649],
                                         [-0.7615941559557649]]},
 'laguerre_rsi': {'kwargs': {},
                  'inputs': ['close'],
                  'columns': None,
                  'dtype': 'float64',
                  'finite': [192],
                  'values': [[0.0],
                             [0.7142857142857113],
                             [0.7999999999999969],
                             [1.0],
                             [0.0],
                             [1.0],
                             [0.0],
                             [0.948417542700375],
                             [0.0]]},
 'mama': {'kwargs': {},
          'inputs': ['close'],
          'columns': None,
          'dtype': 'float64',
          'finite': [192],
          'values': [[100.0],
                     [100.25740395925452],
                     [100.62812751823147],
                     [102.00676987556204],
                     [101.51164343665721],
                     [100.92235526827983],
                     [101.34399622911087],
                     [101.84602133299433],
                     [103.67380342948964]]},
 'roofing_filter': {'kwargs': {},
                    'inputs': ['close'],
                    'columns': None,
                    'dtype': 'float64',
                    'finite': [190],
                    'values': [[None],
                               [None],
                               [-0.0035576302254107617],
                               [-0.5201285501672697],
                               [-3.3154278617233146],
                               [0.7947439896823497],
                               [-1.597422559495768],
                               [0.9169038941561739],
                               [-1.3024212989187793]]},
 'sinewave_indicator': {'kwargs': {},
                        'inputs': ['close'],
                        'columns': ['sine', 'lead_sine'],
                        'dtype': 'float64',
                        'finite': [192, 192],
                        'values': [[0.0, 0.7071067811865475],
                                   [0.0, 0.7071067811865475],
                                   [0.0, 0.7071067811865475],
                                   [1.0, 0.7071067811865476],
                                   [-0.8741897812291654, -0.9615055567133868],
                                   [0.3150048889027431, 0.8938501022286606],
                                   [0.0035680479086626278, -0.704579289224256],
                                   [0.9805172878106548, 0.8322293943080495],
                                   [-0.9204756302348758, -0.9272118667517794]]},
 'supersmoother': {'kwargs': {},
                   'inputs': ['close'],
                   'columns': None,
                   'dtype': 'float64',
                   'finite': [192],
                   'values': [[100.0],
                              [100.25740395925452],
                              [100.48971089417927],
                              [101.94201931640089],
                              [100.01839267615688],
                              [102.22398966172457],
                              [99.97831958972228],
                              [102.2112586501081],
                              [103.50239597963116]]}}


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


def test_phase_units_lead_offset_and_percent_scale():
    price = observations()["close"]
    phase = features.dominant_cycle_phase(price)
    np.testing.assert_allclose(features.dominant_cycle_phase(price, unit="rad"),
                               np.deg2rad(phase), equal_nan=True)
    sine = features.sinewave_indicator(price, lead_degrees=30)
    np.testing.assert_allclose(sine.sine, np.sin(np.deg2rad(phase)), equal_nan=True)
    np.testing.assert_allclose(sine.lead_sine, np.sin(np.deg2rad(phase+30)), equal_nan=True)
    np.testing.assert_allclose(features.laguerre_rsi(price, as_percent=True),
                               features.laguerre_rsi(price)*100, equal_nan=True)
    assert features.laguerre_rsi(pd.Series([2.]*10)).eq(0).all()


def test_filter_seeds_and_gap_state_are_preserved():
    price = pd.Series([2., 4., 6., 8., np.nan, 12., 14., 16., 18., 20.])
    smooth = features.supersmoother(price)
    np.testing.assert_allclose(smooth.iloc[:2], [2., 3.])
    assert smooth.iloc[4:6].isna().all()
    assert np.isfinite(smooth.iloc[6])
    assert features.roofing_filter(price).iloc[:2].isna().all()
    np.testing.assert_array_equal(features.decycler(price).iloc[:2], price.iloc[:2])
    cycle = features.cyber_cycle(price)
    assert cycle.iloc[4:7].isna().all()
    assert cycle.iloc[7:].isna().all()


def test_frama_warmup_and_trend_trigger():
    price = observations()["close"]
    frama = features.frama(price, price+1, price-1, window=16)
    np.testing.assert_array_equal(frama.frama.iloc[:15], price.iloc[:15])
    assert frama[["alpha", "dimension"]].iloc[:15].isna().all().all()
    assert frama.alpha.dropna().between(2/301, 2/5).all()
    trend = features.instantaneous_trendline(price)
    np.testing.assert_allclose(trend.trigger.iloc[2:],
                               (2*trend.trendline-trend.trendline.shift(2)).iloc[2:])


def test_unscaled_inverse_fisher_and_weighted_center_of_gravity():
    price = pd.Series([1., 2., 4.])
    np.testing.assert_allclose(features.inverse_fisher_transform(price, normalize=False,
                                                               scale=.5), np.tanh(price*.5))
    expected = -(1*4+2*2+3*1)/7
    assert features.center_of_gravity(price, window=3).iloc[-1] == expected


@pytest.mark.parametrize("name,kwargs", [
    ("supersmoother", {"period": 1}), ("roofing_filter", {"high_pass_period": 5, "low_pass_period": 5}),
    ("decycler", {"period": True}), ("decycler_oscillator", {"fast_period": 30, "slow_period": 10}),
    ("mama", {"fast_limit": .1, "slow_limit": .5}), ("fama", {"fast_limit": float("nan")}),
    ("dominant_cycle_phase", {"unit": "cycles"}), ("laguerre_rsi", {"gamma": 2}),
    ("fisher_transform", {"clip": 1}), ("instantaneous_trendline", {"alpha": -1}),
    ("autocorrelation_periodogram", {"min_period": 10, "max_period": 5}),
])
def test_invalid_cycle_parameters(name, kwargs):
    with pytest.raises((ValueError, TypeError)):
        getattr(features, name)(observations()["close"], **kwargs)


def test_frama_requires_aligned_inputs_and_even_window():
    p = observations()["close"]
    with pytest.raises(ValueError):
        features.frama(p, p+1, p-1, window=15)
    with pytest.raises(ValueError):
        features.frama(p, p.iloc[::-1], p-1)


def test_combined_mesa_matches_frozen_custom_limit_components():
    prices = pd.Series(100+np.sin(np.arange(32)/4), name="close")
    result = features.mesa_components(prices, fast_limit=.4, slow_limit=.1)
    expected = {
        "period": [10., 10., 10., 26.13569507206681],
        "smooth_period": [10., 10., 10., 25.252017482839623],
        "phase": [0., 0., 90., 19.477230887248073],
        "delta_phase": [1., 1., 1., 13.635975517540896],
        "alpha": [.4, .4, .4, .1],
        "mama": [100., 100.09896158370182, 100.89721541073071, 100.20980407545537],
        "fama": [100., 100.01979231674036, 100.52449254455573, 100.24884904474987],
    }
    for name, values in expected.items():
        np.testing.assert_allclose(result[name].iloc[[0, 1, 7, 31]], values, rtol=2e-14, atol=2e-14)
    empty = features.mesa_components(prices.iloc[:0])
    assert empty.empty and list(empty) == list(expected)
