"""Pure calculation contracts and reuse of shared mathematical implementations."""
from __future__ import annotations

import ast
import builtins
from pathlib import Path
import runpy
import socket

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from systematic_trading import features
from systematic_trading.features import _rolling, moving_averages, cycles


def equal(actual, expected):
    if isinstance(actual, pd.DataFrame):
        assert_frame_equal(actual, expected, check_exact=True)
    elif isinstance(actual, pd.Series):
        assert_series_equal(actual, expected, check_exact=True)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key in actual:
            equal(actual[key], expected[key])
    else:
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            equal(a, b)


def _cases():
    root = Path(__file__).parent
    result = {}
    index = pd.date_range("2025-01-01", periods=192, freq="15min", tz="UTC")
    source = pd.Series(100 + np.arange(192)*.02 + np.sin(np.arange(192)/4), index=index, name="close")
    for group in ["feature", "rolling", "normalization", "transform", "statistical", "cycle", "volatility_estimator"]:
        module = runpy.run_path(str(root / f"test_{group}_library_migration.py"))
        if group == "feature":
            names, runner, data = module["FROZEN"], module["_calculate"], module["_bars"](192)
        elif group in {"statistical", "cycle", "volatility_estimator"}:
            names, runner, data = module["CASES"], module["evaluate"], pd.DataFrame(module["observations"]())
        else:
            names, runner, data = module["NAMES"], module["calculate"], source
        for name in names:
            result[name] = (lambda x, n=name, f=runner: f(n, x), data)
    for name in ["ema", "sma", "rsi", "wilder_smooth"]:
        kwargs = {"span": 3} if name == "ema" else {"window": 3}
        result[name] = (lambda x, n=name, k=kwargs: getattr(features, n)(x, **k), source)
    result["kalman_local_linear"] = (lambda x: features.kalman_local_linear(
        x, level_process_variance=.01, drift_process_variance=.001, observation_variance=.1), source)
    result["kalman_mean_reverting"] = (lambda x: features.kalman_mean_reverting(
        x, 100., persistence=.98, process_variance=.01, observation_variance=.1), source)
    result["ohlc_variance_components"] = (lambda x: features.ohlc_variance_components(x, x+1., x-1., x+.2), source)
    result["ewm_mean"] = (lambda x: features.ewm_mean(x, span=3), source)
    result["standardized_change"] = (lambda x: features.standardized_change(x, x*.01), source)
    result["scaled_change"] = (lambda x: features.scaled_change(x, x*.01), source)
    result["har_design"] = (lambda x: features.har_design(x, windows=(3, 8)), source)
    result["cyclical_encoding"] = (lambda x: features.cyclical_encoding(x, period=24.), source)
    result["true_range"] = (lambda x: features.true_range(x+1, x-1, x), source)
    result["atr"] = (lambda x: features.atr(x+1, x-1, x, window=3), source)
    result["lagged_return"] = (lambda x: features.lagged_return(x, periods=3), source)
    result["efficiency_ratio"] = (lambda x: features.efficiency_ratio(x, window=3), source)
    result["rolling_stat"] = (lambda x: features.rolling_stat(x, window=3), source)
    result["rolling_count"] = (lambda x: features.rolling_count(x, window=3), source)
    for name in ["macd_from_ema", "ppo_from_ema"]:
        result[name] = (lambda x, n=name: getattr(features, n)(x, x*.99, signal=3), source)
    result["mesa_components"] = (lambda x: features.mesa_components(x), source)
    result["bars_since_event"] = (lambda x: features.bars_since_event(x.gt(x.shift(1))), source)
    result["event_pulses"] = (lambda x: features.event_pulses(x.gt(x.shift(1))), source)
    result["signed_run_lengths"] = (lambda x: features.signed_run_lengths(x.diff()), source)
    result["cusum_scores"] = (lambda x: features.cusum_scores(x.diff(), threshold=.5), source)
    result["rolling_max_drawdown"] = (lambda x: features.rolling_max_drawdown(x, window=8), source)
    result["rolling_max_drawup"] = (lambda x: features.rolling_max_drawup(x, window=8), source)
    result["sample_entropy"] = (lambda x: features.sample_entropy(x, window=8), source)
    result["confirmed_extrema"] = (lambda x: features.confirmed_extrema(x+1, x-1, left_bars=2, right_bars=3), source)
    result["trade_flow_components"] = (lambda x: features.trade_flow_components(x, x*.8), source)
    result["book_flow_components"] = (lambda x: features.book_flow_components(x, x+.1, x*.1, x*.2), source)
    result["rolling_flow_imbalance"] = (lambda x: features.rolling_flow_imbalance(x, x*2., window=4, normalize=True), source)
    result["vpin"] = (lambda x: features.vpin(x, x*2., window=4), source)
    result["book_depth"] = (lambda x: features.book_depth(
        pd.DataFrame({"level_1": x, "level_2": x*.5}),
        pd.DataFrame({"level_1": x*.8, "level_2": x*.2})), source)
    result["microprice"] = (lambda x: features.microprice(x-.1, x+.1, x*.1, x*.2), source)
    result["quote_midpoint"] = (lambda x: features.quote_midpoint(x-.1, x+.1), source)
    result["quote_metrics"] = (lambda x: features.quote_metrics(x-.1, x+.1), source)
    result["candle_geometry"] = (lambda x: features.candle_geometry(x, x+1., x-1., x+.2), source)
    result["volume_from_pressure"] = (lambda x: features.volume_from_pressure(x, (x-x.shift(1)).clip(-1.,1.)), source)
    result["realized_semivariance"] = (lambda x: features.realized_semivariance(x.diff(), window=8), source)
    result["realized_variation_components"] = (lambda x: features.realized_variation_components(x.diff(), window=8), source)
    result["variance_ratio_components"] = (lambda x: features.variance_ratio_components(x.diff(), x.diff(4), window=8, horizon=4), source)
    result["rolling_mean_reversion"] = (lambda x: features.rolling_mean_reversion(x, window=8), source)
    result["rolling_trend_correlation"] = (lambda x: features.rolling_trend_correlation(x, window=8), source)
    return result


CASES = _cases()


def test_purity_inventory_covers_every_public_feature():
    assert set(CASES) == set(features.__all__)


@pytest.mark.parametrize("name", CASES)
def test_calculations_are_repeatable_and_do_not_mutate_inputs(name):
    call, data = CASES[name]
    data = data.copy(deep=True)
    before = data.copy(deep=True)
    equal(call(data), call(data))
    equal(data, before)


@pytest.mark.parametrize("name", CASES)
def test_prefix_is_independent_of_future_observations(name):
    call, data = CASES[name]
    data = data.copy(deep=True)
    original = call(data)
    modified = data.copy(deep=True)
    modified.iloc[128:] = modified.iloc[128:]*10 + 1
    equal(original.iloc[:128] if not isinstance(original, tuple) else tuple(v.iloc[:128] for v in original),
          call(modified).iloc[:128] if not isinstance(original, tuple) else tuple(v.iloc[:128] for v in call(modified)))


@pytest.mark.parametrize("name", CASES)
def test_calculations_need_no_files_network_or_global_randomness(name, monkeypatch):
    call, data = CASES[name]
    data = data.copy(deep=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("Calculation attempted external I/O or hidden randomness")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    for function in ["seed", "random", "rand", "randn", "default_rng"]:
        monkeypatch.setattr(np.random, function, forbidden)
    call(data)


def test_ols_fits_each_complete_window_once(monkeypatch):
    original = _rolling._fit_ols
    calls = []
    def counted(values):
        calls.append(values.copy())
        return original(values)
    monkeypatch.setattr(_rolling, "_fit_ols", counted)
    values = pd.Series([1., 3., 5., np.nan, 9., 11., 13., 15.])
    slope, intercept, r2 = features.rolling_linear_regression(values, window=3)
    assert len(calls) == 3
    np.testing.assert_allclose(slope, [np.nan, np.nan, 2., np.nan, np.nan, np.nan, 2., 2.], equal_nan=True)
    np.testing.assert_allclose(intercept.iloc[[2, 6, 7]], [1., 9., 11.])
    np.testing.assert_array_equal(r2.iloc[[2, 6, 7]], [1., 1., 1.])


def test_base_moments_have_one_implementation_owner():
    root = Path(features.__file__).parent
    callers = ["moving_averages", "rolling", "momentum", "bands", "volume", "volatility", "normalizations", "statistics", "changes"]
    for name in callers:
        tree = ast.parse((root / f"{name}.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr != "rolling", (name, node.lineno)
                if node.func.attr == "ewm":
                    assert name == "moving_averages", (name, node.lineno)


def test_precomputed_emas_only_require_one_signal_smoothing(monkeypatch):
    prices = pd.Series([10., 12., 11., 15., 14., 16.], name="close")
    fast, slow = features.ema(prices, span=2), features.ema(prices, span=4)
    expected_macd = features.macd(prices, fast=2, slow=4, signal=3)
    expected_ppo = features.ppo(prices, fast=2, slow=4, signal=3)
    original = moving_averages._ewm_values
    calls = []
    def counted(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(moving_averages, "_ewm_values", counted)
    macd = features.macd_from_ema(fast, slow, signal=3)
    assert len(calls) == 1
    ppo = features.ppo_from_ema(fast, slow, signal=3)
    assert len(calls) == 2
    assert list(macd) == ["macd", "signal", "histogram"]
    assert list(ppo) == ["ppo", "signal", "histogram"]
    np.testing.assert_array_equal(macd.to_numpy(), expected_macd.to_numpy())
    np.testing.assert_array_equal(ppo.to_numpy(), expected_ppo.to_numpy())


@pytest.mark.parametrize("name", ["macd_from_ema", "ppo_from_ema"])
def test_supplied_emas_require_matching_indices_and_preserve_empty_schema(name):
    values = pd.Series([1., 2., 3.])
    with pytest.raises(ValueError):
        getattr(features, name)(values, values.iloc[::-1])
    result = getattr(features, name)(values.iloc[:0], values.iloc[:0])
    assert result.empty and len(result.columns) == 3
    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)


def test_mesa_components_are_calculated_once_and_can_be_reused(monkeypatch):
    prices = pd.Series(100+np.sin(np.arange(96)/4), name="close")
    expected_mama, expected_fama = features.mama(prices), features.fama(prices)
    expected_phase = features.dominant_cycle_phase(prices)
    original = cycles.compute_mesa_components
    calls = []
    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(cycles, "compute_mesa_components", counted)
    result = features.mesa_components(prices)
    assert len(calls) == 1
    assert list(result) == ["period", "smooth_period", "phase", "delta_phase", "alpha", "mama", "fama"]
    np.testing.assert_array_equal(result.mama, expected_mama)
    np.testing.assert_array_equal(result.fama, expected_fama)
    np.testing.assert_array_equal(result.phase, expected_phase)
    assert len(calls) == 1
