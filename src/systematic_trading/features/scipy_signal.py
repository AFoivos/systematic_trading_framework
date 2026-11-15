"""Optional pure signal-processing tools; install the signal extra before importing."""

from __future__ import annotations

from numbers import Integral
import numpy as np
import pandas as pd
from scipy.signal import hilbert as _analytic_signal
from ._validation import _aligned


def _hilbert_values(
    values: np.ndarray,
    *,
    window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    amplitude = np.full(
        shape=len(values),
        fill_value=np.nan,
        dtype=float
    )
    phase = np.full(
        shape=len(values),
        fill_value=np.nan,
        dtype=float
    )
    frequency = np.full(
        shape=len(values),
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(
        window - 1,
        len(values)
    ):
        sample = values[idx - window + 1 : idx + 1]
        if not np.isfinite(sample).all():
            continue
        centered = sample - np.mean(a=sample)
        analytic = _analytic_signal(centered)
        endpoint_phase = np.unwrap(np.angle(analytic))
        amplitude[idx] = float(np.abs(analytic[-1]))
        phase[idx] = float(endpoint_phase[-1])
        frequency[idx] = float((endpoint_phase[-1] - endpoint_phase[-2]) / (2.0 * np.pi))
    return amplitude, phase, frequency


def hilbert_endpoint(
    values: pd.Series,
    *,
    window: int = 64
) -> pd.DataFrame:
    """Return trailing Hilbert endpoint amplitude, phase and instantaneous_frequency.

    Mean-center each complete finite window, run SciPy Hilbert once and retain
    its last analytic-signal observation. Amplitude has the input units; unwrapped
    phase is radians and frequency is cycles per observation, without conversion
    to clock time. Phase is unwrapped within each window, not across outputs.
    All columns are float64; preserve index/warm-up and nonfinite-window NaNs.
    No future observation, derived cycle gate or implicit frequency is used.
    """
    _aligned(values)
    if isinstance(window, bool) or not isinstance(window, Integral) or window < 4:
        raise ValueError("window must be an integer greater than or equal to 4.")
    result = _hilbert_values(
        values=values.astype(dtype=float).to_numpy(),
        window=window
    )
    return pd.DataFrame(
        data=dict(
            zip(
                ("amplitude", "phase", "instantaneous_frequency"),
                result
            )
        ),
        index=values.index
    )
