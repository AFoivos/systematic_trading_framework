"""Causal MESA and recursive Ehlers kernels shared by public indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from ._validation import (
    _validate_integral_parameter as validate_int,
    _validate_real_parameter as validate_float,
)

EPSILON = 1e-12


def validate_mama_limits(
    fast_limit: float,
    slow_limit: float
) -> tuple[float, float]:
    """
    Validate MAMA smoothing limits in (0, 1], requiring slow_limit not to exceed
    fast_limit. Return the resolved fast and slow values.

    Parameters
    ----------
    fast_limit : float
        Upper smoothing-coefficient limit for MAMA's adaptive updates.
    slow_limit : float
        Lower smoothing-coefficient limit; must not exceed fast_limit.
    """
    fast = validate_float(
        value=fast_limit,
        name="fast_limit",
        minimum=EPSILON,
        maximum=1.0
    )
    slow = validate_float(
        value=slow_limit,
        name="slow_limit",
        minimum=EPSILON,
        maximum=1.0
    )
    if slow > fast:
        raise ValueError("slow_limit must be less than or equal to fast_limit.")
    return fast, slow


def as_float_array(series: pd.Series) -> np.ndarray:
    """Convert a supplied Series to a float64 array without sorting or filling.

    Row order and missing values are preserved; nonnumeric values raise the
    pandas conversion error. The array is consumed by internal recursive kernels."""
    return series.astype(dtype=float).to_numpy()


def compute_weighted_smooth(values: np.ndarray) -> np.ndarray:
    """
    Smooth finite four-point windows with weights 1, 2, 3, 4 from oldest to newest. Copy
    finite observations during the first three rows and preserve invalid windows as NaN.

    Parameters
    ----------
    values : np.ndarray
        Numeric observations in chronological order; missing values remain unavailable
        to complete-window calculations.
    """
    smooth = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    for idx in range(values.size):
        if idx < 3:
            if np.isfinite(values[idx]):
                smooth[idx] = values[idx]
            continue
        sample = values[idx - 3 : idx + 1]
        if np.isfinite(sample).all():
            smooth[idx] = (
                4.0 * sample[3] + 3.0 * sample[2] + 2.0 * sample[1] + sample[0]
            ) / 10.0
    return smooth


def _fir_hilbert(
    values: np.ndarray,
    idx: int,
    scale: float
) -> float:
    if idx < 6:
        return 0.0
    sample = values[[idx, idx - 2, idx - 4, idx - 6]]
    if not np.isfinite(sample).all():
        return 0.0
    return (
        0.0962 * sample[0]
        + 0.5769 * sample[1]
        - 0.5769 * sample[2]
        - 0.0962 * sample[3]
    ) * scale


def compute_mesa_components(
    values: np.ndarray,
    *,
    fast_limit: float = 0.5,
    slow_limit: float = 0.05
) -> dict[str, np.ndarray]:
    """Compute causal MESA phase, period, MAMA, and FAMA components."""
    fast, slow = validate_mama_limits(
        fast_limit=fast_limit,
        slow_limit=slow_limit
    )
    size = values.size
    smooth = compute_weighted_smooth(values=values)
    detrender = np.zeros(
        shape=size,
        dtype=float
    )
    q1 = np.zeros(
        shape=size,
        dtype=float
    )
    i1 = np.zeros(
        shape=size,
        dtype=float
    )
    ji = np.zeros(
        shape=size,
        dtype=float
    )
    jq = np.zeros(
        shape=size,
        dtype=float
    )
    i2 = np.zeros(
        shape=size,
        dtype=float
    )
    q2 = np.zeros(
        shape=size,
        dtype=float
    )
    re = np.zeros(
        shape=size,
        dtype=float
    )
    im = np.zeros(
        shape=size,
        dtype=float
    )

    period = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=float
    )
    smooth_period = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=float
    )
    phase = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=float
    )
    delta_phase = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=float
    )
    alpha = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=float
    )
    mama = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=float
    )
    fama = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=float
    )

    previous_period = 10.0
    previous_smooth_period = 10.0
    previous_phase = 0.0
    previous_mama = np.nan
    previous_fama = np.nan

    for idx in range(size):
        price = values[idx]
        if not np.isfinite(price):
            continue
        if np.isnan(previous_mama):
            previous_mama = price
            previous_fama = price

        scale = 0.075 * previous_period + 0.54
        detrender[idx] = _fir_hilbert(
            values=smooth,
            idx=idx,
            scale=scale
        )
        q1[idx] = _fir_hilbert(
            values=detrender,
            idx=idx,
            scale=scale
        )
        i1[idx] = detrender[idx - 3] if idx >= 3 else 0.0
        ji[idx] = _fir_hilbert(
            values=i1,
            idx=idx,
            scale=scale
        )
        jq[idx] = _fir_hilbert(
            values=q1,
            idx=idx,
            scale=scale
        )

        raw_i2 = i1[idx] - jq[idx]
        raw_q2 = q1[idx] + ji[idx]
        i2[idx] = 0.2 * raw_i2 + 0.8 * (i2[idx - 1] if idx > 0 else 0.0)
        q2[idx] = 0.2 * raw_q2 + 0.8 * (q2[idx - 1] if idx > 0 else 0.0)

        raw_re = i2[idx] * (i2[idx - 1] if idx > 0 else 0.0) + q2[idx] * (
            q2[idx - 1] if idx > 0 else 0.0
        )
        raw_im = i2[idx] * (q2[idx - 1] if idx > 0 else 0.0) - q2[idx] * (
            i2[idx - 1] if idx > 0 else 0.0
        )
        re[idx] = 0.2 * raw_re + 0.8 * (re[idx - 1] if idx > 0 else 0.0)
        im[idx] = 0.2 * raw_im + 0.8 * (im[idx - 1] if idx > 0 else 0.0)

        current_period = previous_period
        angle = (
            abs(
                np.arctan2(
                    im[idx],
                    re[idx]
                )
            )
            if abs(re[idx]) > EPSILON or abs(im[idx]) > EPSILON
            else 0.0
        )
        if angle > EPSILON:
            raw_period = 2.0 * np.pi / angle
            raw_period = min(
                raw_period,
                1.5 * previous_period
            )
            raw_period = max(
                raw_period,
                0.67 * previous_period
            )
            raw_period = min(
                max(
                    raw_period,
                    6.0
                ),
                50.0
            )
            current_period = 0.2 * raw_period + 0.8 * previous_period

        current_smooth_period = 0.33 * current_period + 0.67 * previous_smooth_period
        current_phase = previous_phase
        if abs(i1[idx]) > EPSILON or abs(q1[idx]) > EPSILON:
            current_phase = float(
                np.degrees(
                    np.arctan2(
                        q1[idx],
                        i1[idx]
                    )
                )
            )
            if current_phase < 0.0:
                current_phase += 360.0

        current_delta_phase = previous_phase - current_phase
        if previous_phase < 90.0 and current_phase > 270.0:
            current_delta_phase = previous_phase + 360.0 - current_phase
        if current_delta_phase < 1.0:
            current_delta_phase = 1.0

        current_alpha = min(
            fast,
            max(
                slow,
                fast / current_delta_phase
            )
        )
        current_mama = current_alpha * price + (1.0 - current_alpha) * previous_mama
        current_fama = (
            0.5 * current_alpha * current_mama
            + (1.0 - 0.5 * current_alpha) * previous_fama
        )

        period[idx] = current_period
        smooth_period[idx] = current_smooth_period
        phase[idx] = current_phase
        delta_phase[idx] = current_delta_phase
        alpha[idx] = current_alpha
        mama[idx] = current_mama
        fama[idx] = current_fama

        previous_period = current_period
        previous_smooth_period = current_smooth_period
        previous_phase = current_phase
        previous_mama = current_mama
        previous_fama = current_fama

    return {
        "period": period,
        "smooth_period": smooth_period,
        "phase": phase,
        "delta_phase": delta_phase,
        "alpha": alpha,
        "mama": mama,
        "fama": fama,
    }


def compute_high_pass(
    values: np.ndarray,
    *,
    period: int
) -> np.ndarray:
    """
    Apply the recursive two-pole high-pass filter for the specified period. Initialize
    the first two finite observations to zero and leave windows with missing inputs
    undefined.

    Parameters
    ----------
    values : np.ndarray
        Numeric observations in chronological order; missing values remain unavailable
        to complete-window calculations.
    period : int
        Trailing calculation length, expressed in observations.
    """
    period = validate_int(
        value=period,
        name="period",
        minimum=3
    )
    return _high_pass_values(
        values=values,
        period=period
    )[0]


def compute_decycler(
    values: np.ndarray,
    *,
    period: int
) -> np.ndarray:
    """
    Subtract the high-pass component from each finite price observation. Preserve NaN
    where either the source or filter output is unavailable.

    Parameters
    ----------
    values : np.ndarray
        Numeric observations in chronological order; missing values remain unavailable
        to complete-window calculations.
    period : int
        Trailing calculation length, expressed in observations.
    """
    high_pass = compute_high_pass(
        values=values,
        period=period
    )
    decycler = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    valid = np.isfinite(values) & np.isfinite(high_pass)
    decycler[valid] = values[valid] - high_pass[valid]
    return decycler


def compute_supersmoother(
    values: np.ndarray,
    *,
    period: int
) -> np.ndarray:
    """Validate the smoothing period and delegate to the common recursion."""
    period = validate_int(
        value=period,
        name="period",
        minimum=2
    )
    return _supersmoother_values(
        values=values,
        period=period
    )


def rolling_min_max(
    values: np.ndarray,
    *,
    idx: int,
    window: int
) -> tuple[float, float] | None:
    """Return trailing min/max ending at idx, or None without a full finite window."""
    if idx + 1 < window:
        return None
    sample = values[idx - window + 1 : idx + 1]
    if not np.isfinite(sample).all():
        return None
    return float(np.min(a=sample)), float(np.max(a=sample))


def normalize_to_unit_interval(
    value: float,
    low: float,
    high: float
) -> float:
    """Map low/high to -1/+1 without clipping; return zero for ranges within epsilon."""
    if abs(high - low) <= EPSILON:
        return 0.0
    return 2.0 * ((value - low) / (high - low) - 0.5)


def _supersmoother_values(
    values: np.ndarray,
    *,
    period: int
) -> np.ndarray:
    return _low_pass_values(
        values=values,
        period=period,
        seed="prices"
    )


def _high_pass_values(
    values: np.ndarray,
    *,
    period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return visible high-pass outputs, zero-backed states and update availability."""
    output = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    state = np.zeros(
        shape=values.size,
        dtype=float
    )
    updates = np.zeros(
        shape=values.size,
        dtype=bool
    )
    angle = 0.707 * 2.0 * np.pi / period
    alpha = (np.cos(angle) + np.sin(angle) - 1.0) / np.cos(angle)
    for idx in range(values.size):
        if not np.isfinite(values[idx]):
            continue
        if idx < 2:
            output[idx] = 0.0
            continue
        if not np.isfinite(values[idx - 2 : idx + 1]).all():
            continue
        state[idx] = (
            (1.0 - alpha / 2.0) ** 2
            * (values[idx] - 2.0 * values[idx - 1] + values[idx - 2])
            + 2.0 * (1.0 - alpha) * state[idx - 1]
            - (1.0 - alpha) ** 2 * state[idx - 2]
        )
        output[idx] = state[idx]
        updates[idx] = True
    return output, state, updates


def _low_pass_values(
    values: np.ndarray,
    *,
    period: int,
    seed: str,
    updates: np.ndarray | None = None
) -> np.ndarray:
    """Run one two-pole low-pass recurrence with explicit seed and update policy.

    Price seeds preserve standalone SuperSmoother behavior. Zero seeds and an
    externally supplied mask preserve roofing's startup and missing-window state.
    """
    result = np.full(
        shape=values.size,
        fill_value=np.nan,
        dtype=float
    )
    state = np.zeros(
        shape=values.size,
        dtype=float
    )
    if seed not in {"prices", "zero"}:
        raise ValueError("seed must be prices or zero.")
    if seed == "prices":
        if values.size and np.isfinite(values[0]):
            state[0] = values[0]
            result[0] = state[0]
        if values.size > 1 and np.isfinite(values[:2]).all():
            state[1] = (values[0] + values[1]) / 2.0
            result[1] = state[1]
    a1 = np.exp(-np.sqrt(2.0) * np.pi / period)
    c2 = 2.0 * a1 * np.cos(np.sqrt(2.0) * np.pi / period)
    c3 = -(a1**2)
    c1 = 1.0 - c2 - c3
    for idx in range(
        2,
        values.size
    ):
        available = (
            np.isfinite(values[idx - 1 : idx + 1]).all()
            if updates is None
            else updates[idx]
        )
        if not available:
            continue
        state[idx] = (
            c1 * (values[idx] + values[idx - 1]) / 2.0
            + c2 * state[idx - 1]
            + c3 * state[idx - 2]
        )
        result[idx] = state[idx]
    return result


def _roofing_values(
    values: np.ndarray,
    *,
    high_pass_period: int,
    low_pass_period: int
) -> np.ndarray:
    _, high_pass_state, updates = _high_pass_values(
        values=values,
        period=high_pass_period
    )
    return _low_pass_values(
        values=high_pass_state,
        period=low_pass_period,
        seed="zero",
        updates=updates
    )
