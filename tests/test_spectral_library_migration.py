"""Optional SciPy endpoint contracts; run in the isolated signal-extra environment."""
from __future__ import annotations

import builtins
from pathlib import Path
import runpy
import socket
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

pytest.importorskip("scipy", reason="Numerical Hilbert checks require the optional signal extra.")
from systematic_trading.features import scipy_signal


def test_endpoint_units_mean_centering_and_within_window_unwrap():
    values = pd.Series([11., 10., 9., 10., 11., 10., 9., 10.], name="price")
    result = scipy_signal.hilbert_endpoint(values, window=4)
    assert result.iloc[:3].isna().all().all()
    np.testing.assert_allclose(result.amplitude.iloc[3:], 1., atol=1e-15)
    np.testing.assert_allclose(result.instantaneous_frequency.iloc[3:], .25, atol=1e-15)
    np.testing.assert_allclose(result.phase.iloc[3:], [1.5*np.pi, 2*np.pi, 2.5*np.pi, np.pi, 1.5*np.pi], atol=1e-15)
    assert all(dtype == np.dtype("float64") for dtype in result.dtypes)


def test_hilbert_runs_once_per_complete_finite_window(monkeypatch):
    values = pd.Series([1., 0., -1., 0., 1., 0., -1., 0.])
    original = scipy_signal._analytic_signal
    calls = []
    def counted(sample):
        calls.append(sample.copy())
        return original(sample)
    monkeypatch.setattr(scipy_signal, "_analytic_signal", counted)
    scipy_signal.hilbert_endpoint(values, window=4)
    assert len(calls) == 5
    calls.clear()
    values.iloc[3] = np.nan
    result = scipy_signal.hilbert_endpoint(values, window=4)
    assert len(calls) == 1
    assert result.iloc[:7].isna().all().all()
    assert result.iloc[7].notna().all()


def test_spectral_calculation_is_pure_and_prefix_invariant(monkeypatch):
    index = pd.date_range("2025-01-01", periods=48, freq="15min", tz="UTC")
    values = pd.Series(100+np.sin(np.arange(48)/3), index=index, name="x")
    before = values.copy(deep=True)
    result = scipy_signal.hilbert_endpoint(values, window=8)
    assert_frame_equal(result.iloc[:24], scipy_signal.hilbert_endpoint(values.iloc[:24], window=8), check_exact=True)
    def forbidden(*args, **kwargs):
        raise AssertionError("Signal calculation attempted I/O or hidden randomness")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    assert_frame_equal(result, scipy_signal.hilbert_endpoint(values, window=8), check_exact=True)
    assert_series_equal(values, before, check_exact=True)


@pytest.mark.parametrize("window", [0, 3, True, 4.5])
def test_hilbert_window_argument_domain(window):
    with pytest.raises(ValueError):
        scipy_signal.hilbert_endpoint(pd.Series([1., 2., 3., 4.]), window=window)


def test_hilbert_empty_and_flat_windows_keep_schema_and_zero_amplitude():
    empty = scipy_signal.hilbert_endpoint(pd.Series(dtype=float))
    assert empty.empty
    assert list(empty) == ["amplitude", "phase", "instantaneous_frequency"]
    flat = scipy_signal.hilbert_endpoint(pd.Series([5.]*8), window=4)
    np.testing.assert_array_equal(flat.iloc[3:].to_numpy(), np.zeros((5, 3)))


def test_optional_example_runs_against_the_imported_library(capsys):
    example = Path(__file__).resolve().parents[1] / "examples" / "hilbert_endpoint.py"
    runpy.run_path(str(example), run_name="__main__")
    assert "Hilbert endpoint on synthetic observations" in capsys.readouterr().out
