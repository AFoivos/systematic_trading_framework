"""Independent numerical, temporal and purity contracts for state-space tools."""
from __future__ import annotations

import builtins
import os
import socket

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from systematic_trading import features
from systematic_trading.features import state_space


def local(values, **kwargs):
    parameters = dict(level_process_variance=0., drift_process_variance=0., observation_variance=1.)
    parameters.update(kwargs)
    return features.kalman_local_linear(values, **parameters)


def scalar(values, **kwargs):
    parameters = dict(baseline=0., persistence=.5, process_variance=.25, observation_variance=1.)
    parameters.update(kwargs)
    return features.kalman_mean_reverting(values, **parameters)


def test_local_linear_independent_rational_values_and_missing_prediction():
    values = pd.Series([1., 2., np.nan, 3.], index=pd.Index([3, 1, 1, 0], name="row"))
    result = local(values)
    expected = pd.DataFrame({
        "level": [1., 5/3, 2., 49/17], "drift": [0., 1/3, 1/3, 9/17],
        "level_variance": [1., 2/3, 2., 14/17],
        "level_drift_covariance": [0., 1/3, 1., 5/17],
        "drift_variance": [1., 2/3, 2/3, 3/17],
        "innovation": [np.nan, 1., np.nan, 2/3],
        "innovation_variance": [np.nan, 3., np.nan, 17/3],
        "innovation_z": [np.nan, 1/np.sqrt(3), np.nan, (2/3)/np.sqrt(17/3)],
    }, index=values.index)
    assert_frame_equal(result, expected, rtol=1e-14, atol=1e-14)


def test_mean_reverting_independent_rational_values_and_units():
    result = scalar(pd.Series([1., 2., np.nan, 3.]))
    expected = pd.DataFrame({
        "state": [1., 1., .5, 15/16], "state_variance": [1., 1/3, 1/3, 1/4],
        "innovation": [np.nan, 1.5, np.nan, 11/4],
        "innovation_variance": [np.nan, 1.5, np.nan, 4/3],
        "innovation_z": [np.nan, 1.5/np.sqrt(1.5), np.nan, (11/4)/np.sqrt(4/3)],
    })
    assert_frame_equal(result, expected, rtol=1e-14, atol=1e-14)


def test_explicit_elapsed_steps_do_not_rescale_supplied_process_variances():
    values = pd.Series([1., np.nan, np.nan])
    result = scalar(values, baseline=2., elapsed_steps=pd.Series([1., 2., .5]), process_variance=.1)
    np.testing.assert_allclose(result.state, [1., 1.75, 2.-.25*np.sqrt(.5)], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result.state_variance, [1., .1625, .18125], rtol=0, atol=1e-15)
    result = local(values.iloc[:2], elapsed_steps=pd.Series([1., 2.]), drift_persistence=.5,
                   level_process_variance=.1, drift_process_variance=.2)
    np.testing.assert_allclose(result.iloc[1][["level_variance", "level_drift_covariance", "drift_variance"]],
                               [5.1, .5, .2625], rtol=0, atol=1e-15)


@pytest.mark.parametrize("calculate", [local, scalar])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_observations_predict_without_fabricated_measurements(calculate, bad):
    values = pd.Series([bad, 1., bad, 2.])
    result = calculate(values)
    assert result.iloc[0].isna().all()
    assert result.iloc[1][["innovation", "innovation_variance", "innovation_z"]].isna().all()
    assert result.iloc[2][["innovation", "innovation_variance", "innovation_z"]].isna().all()
    assert np.isfinite(result.iloc[2, 0]) and np.isfinite(result.iloc[3, 0])


@pytest.mark.parametrize("calculate", [local, scalar])
def test_empty_all_missing_and_index_metadata_are_preserved(calculate):
    index = pd.DatetimeIndex(["2025-01-03", "2025-01-01", "2025-01-01", None], tz="UTC", name="time").as_unit("s")
    values = pd.Series([1., 2., np.nan, 3.], index=index, dtype="float32")
    result = calculate(values)
    assert result.index.equals(index) and result.index.unit == "s"
    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)
    assert calculate(values.iloc[:0]).empty
    assert calculate(values*float("nan")).isna().all().all()


def test_clipping_is_opt_in_and_retains_raw_innovation_diagnostics():
    values = pd.Series([10., 100.])
    plain = scalar(values, baseline=10., persistence=1., process_variance=0.)
    huber = scalar(values, baseline=10., persistence=1., process_variance=0., huber_threshold=1.)
    bounded = scalar(values, baseline=10., persistence=1., process_variance=0., state_bounds=(0., 20.))
    assert plain.state.iloc[-1] == 55.
    assert huber.state.iloc[-1] == pytest.approx(10.+.5*np.sqrt(2.))
    assert bounded.state.iloc[-1] == 20.
    for output in [plain, huber, bounded]:
        assert output.innovation.iloc[-1] == 90.
        assert output.state_variance.iloc[-1] == .5
    assert scalar(pd.Series([-100.]), state_bounds=(-2., 2.)).state.iloc[0] == -2.
    ordinary = local(values)
    robust = local(values, huber_threshold=1.)
    assert robust.level.iloc[-1] < ordinary.level.iloc[-1]
    assert robust.innovation.iloc[-1] == ordinary.innovation.iloc[-1] == 90.


def test_variance_floor_is_explicit_and_does_not_rewrite_seed_covariance():
    values = pd.Series([1., np.nan])
    result = scalar(values, initial_variance=0., process_variance=0., variance_floor=.01)
    np.testing.assert_array_equal(result.state_variance, [0., .01])
    result = local(values, initial_covariance=((0., 0.), (0., 0.)), variance_floor=.01)
    np.testing.assert_array_equal(result.level_variance, [0., .01])
    np.testing.assert_array_equal(result.drift_variance, [0., .01])


@pytest.mark.parametrize("calculate", [local, scalar])
def test_series_parameters_are_positional_aligned_and_never_mutated(calculate):
    index = pd.Index([2, 1, 1, 0])
    values = pd.Series([1., 2., np.nan, 4.], index=index)
    noise = pd.Series([1., .5, 1., 2.], index=index)
    before = values.copy(), noise.copy()
    result = calculate(values, observation_variance=noise)
    assert result.index.equals(index)
    assert_series_equal(values, before[0], check_exact=True)
    assert_series_equal(noise, before[1], check_exact=True)
    with pytest.raises(ValueError, match="identical index"):
        calculate(values, observation_variance=noise.reset_index(drop=True))


@pytest.mark.parametrize("calculate", [local, scalar])
@pytest.mark.parametrize("name,bad", [("observation_variance", 0.), ("observation_variance", -1.),
                                     ("observation_variance", np.nan), ("observation_variance", True),
                                     ("elapsed_steps", 0.), ("elapsed_steps", -1.),
                                     ("elapsed_steps", np.inf), ("huber_threshold", 0.),
                                     ("variance_floor", 0.), ("variance_floor", True)])
def test_invalid_common_parameters_raise(calculate, name, bad):
    with pytest.raises((TypeError, ValueError)):
        calculate(pd.Series([1., 2.]), **{name: bad})


@pytest.mark.parametrize("covariance", [((1., 1.), (0., 1.)), ((1., 2.), (2., 1.)),
                                        ((-1., 0.), (0., 1.)), [1., 1.], ((np.inf, 0.), (0., 1.))])
def test_initial_covariance_domain(covariance):
    with pytest.raises(ValueError, match="symmetric PSD"):
        local(pd.Series([1.]), initial_covariance=covariance)


@pytest.mark.parametrize("kwargs", [{"persistence": -1.}, {"persistence": 1.1},
                                    {"process_variance": -1.}, {"initial_variance": -1.},
                                    {"baseline": np.nan}, {"state_bounds": (1., 0.)},
                                    {"state_bounds": (0., np.inf)}, {"state_bounds": (True, 2.)},
                                    {"state_bounds": (0.,)}])
def test_scalar_specific_domains(kwargs):
    with pytest.raises((TypeError, ValueError)):
        scalar(pd.Series([1., 2.]), **kwargs)


def test_local_specific_domains_and_inputs():
    for kwargs in [{"drift_persistence": 1.1}, {"level_process_variance": -1.}, {"drift_process_variance": -1.}]:
        with pytest.raises(ValueError):
            local(pd.Series([1.]), **kwargs)
    with pytest.raises(TypeError):
        local(np.asarray([1., 2.]))
    with pytest.raises((TypeError, ValueError)):
        scalar(pd.Series(["invalid"]))
    with pytest.raises(ValueError):
        scalar(pd.Series([], dtype=float), observation_variance=-1.)


@pytest.mark.parametrize("calculate", [local, scalar])
def test_filter_prefix_is_independent_of_future_observations_and_parameters(calculate):
    index = pd.date_range("2025-01-01", periods=60, freq="h", tz="UTC")
    values = pd.Series(10.+np.sin(np.arange(60)/7.), index=index)
    noise = pd.Series(1.+np.arange(60)*.001, index=index)
    full = calculate(values, observation_variance=noise)
    prefix = calculate(values.iloc[:30], observation_variance=noise.iloc[:30])
    assert_frame_equal(full.iloc[:30], prefix, check_exact=True)
    changed, changed_noise = values.copy(), noise.copy()
    changed.iloc[30:] = -999.
    changed_noise.iloc[30:] = 999.
    assert_frame_equal(full.iloc[:30], calculate(changed, observation_variance=changed_noise).iloc[:30], check_exact=True)


def test_one_pass_owns_each_measurement_update_for_all_combined_outputs(monkeypatch):
    original = state_space._measurement_update_values
    calls = []
    def counted(*args, **kwargs):
        calls.append(kwargs["local_linear"])
        return original(*args, **kwargs)
    monkeypatch.setattr(state_space, "_measurement_update_values", counted)
    values = pd.Series([np.nan, 1., 2., np.nan, 3.])
    local(values)
    assert calls == [True, True]
    calls.clear()
    scalar(values)
    assert calls == [False, False]


@pytest.mark.parametrize("calculate", [local, scalar])
def test_no_io_environment_hidden_randomness_or_mutation(calculate, monkeypatch):
    values = pd.Series([np.nan, 1., 2., 3.])
    before = values.copy(deep=True)
    expected = calculate(values)
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected I/O, environment or randomness")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(os, "getenv", forbidden)
    for name in ["seed", "random", "default_rng"]:
        monkeypatch.setattr(np.random, name, forbidden)
    assert_frame_equal(calculate(values), expected, check_exact=True)
    mutated = calculate(values)
    mutated.iloc[:] = -999.
    assert_frame_equal(calculate(values), expected, check_exact=True)
    assert_series_equal(values, before, check_exact=True)


def test_local_covariances_remain_psd_for_correlated_initial_state():
    values = pd.Series(5.+np.sin(np.arange(100)/4.))
    values.iloc[20:25] = np.nan
    result = local(values, initial_covariance=((1., .5), (.5, 2.)),
                   level_process_variance=.01, drift_process_variance=.001,
                   drift_persistence=np.float32(.9), huber_threshold=2.)
    matrices = np.zeros((len(result), 2, 2))
    matrices[:, 0, 0] = result.level_variance
    matrices[:, 1, 1] = result.drift_variance
    matrices[:, 0, 1] = matrices[:, 1, 0] = result.level_drift_covariance
    assert np.isfinite(matrices).all()
    assert (np.linalg.eigvalsh(matrices) >= -1e-14).all()


@pytest.mark.parametrize("calculate", [local, scalar])
def test_unrepresentable_arithmetic_raises_without_silent_repair(calculate):
    with np.errstate(over="ignore", invalid="ignore"):
        with pytest.raises(ValueError, match="arithmetic produced nonfinite"):
            calculate(pd.Series([1.7e308, -1.7e308]))
