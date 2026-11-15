"""Causal state-space filters from supplied observations and noise variances."""

from __future__ import annotations

from numbers import Real

import numpy as np
import pandas as pd

from ._validation import (
    _aligned,
    _finite_real,
    finite_non_negative,
    positive_float,
    probability,
)


def _symmetric(covariance):
    return 0.5 * (covariance + covariance.T)


def _bounded_state(
    state,
    bounds
):
    return float(state) if bounds is None else float(
        np.clip(
            state,
            *bounds
        )
    )


def _measurement_update_values(
    predicted_state,
    predicted_covariance,
    observation,
    observation_variance,
    *,
    local_linear,
    huber_threshold,
    variance_floor,
    identity,
    observation_matrix
):
    """Own innovation/gain/Joseph updates, retaining scalar/matrix arithmetic order."""
    predicted_observation = predicted_state[0] if local_linear else predicted_state
    innovation = float(observation - predicted_observation)
    predicted_variance = (
        predicted_covariance[0, 0] if local_linear else predicted_covariance
    )
    innovation_variance = float(predicted_variance + observation_variance)
    scale = np.sqrt(
        max(
            innovation_variance,
            variance_floor
        )
    )
    used_innovation = innovation
    if huber_threshold is not None:
        used_innovation = float(
            np.clip(
                a=innovation,
                a_min=-huber_threshold * scale,
                a_max=huber_threshold * scale
            )
        )
    gain = (
        predicted_covariance[:, 0] if local_linear else predicted_covariance
    ) / innovation_variance
    state = predicted_state + gain * used_innovation
    if local_linear:
        residual = identity - np.outer(
            gain,
            observation_matrix
        )
        covariance = (
            residual @ predicted_covariance @ residual.T
            + observation_variance * np.outer(
                gain,
                gain
            )
        )
    else:
        covariance = (
            1.0 - gain
        ) ** 2 * predicted_covariance + gain**2 * observation_variance
    return state, covariance, innovation, innovation_variance, innovation / scale


def _state_space_values(
    observations,
    parameters,
    *,
    local_linear,
    persistence,
    huber_threshold,
    variance_floor,
    state_bounds=None,
    initial_innovation=np.nan,
    check_finite=False
):
    """Own one filtering pass; adapters supply coefficients, never state recurrences.

    The private coefficient callback keeps source-only noise/gap policies outside
    the numerical owner. Scalar and matrix profiles preserve their respective
    floating-point order. No callback is accepted by the public interface.
    """
    size, dimension = len(observations), 2 if local_linear else 1
    states = np.full(
        shape=(size, dimension),
        fill_value=np.nan,
        dtype=np.float64
    )
    covariances = np.full(
        shape=(size, dimension, dimension),
        fill_value=np.nan,
        dtype=np.float64
    )
    innovations = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=np.float64
    )
    innovation_variances = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=np.float64
    )
    innovation_z = np.full(
        shape=size,
        fill_value=np.nan,
        dtype=np.float64
    )
    identity = np.eye(
        N=2,
        dtype=np.float64
    ) if local_linear else None
    observation_matrix = (
        np.asarray(
            a=[1.0, 0.0],
            dtype=np.float64
        ) if local_linear else None
    )
    state = covariance = None
    for position, raw_observation in enumerate(iterable=observations):
        observation = float(raw_observation)
        finite = bool(np.isfinite(observation))
        if state is None:
            if not finite:
                continue
            step = parameters(
                position,
                False,
                True
            )
            if local_linear:
                state = np.asarray(
                    a=[observation, 0.0],
                    dtype=np.float64
                )
                covariance = np.array(
                    object=step["initial_covariance"],
                    dtype=np.float64,
                    copy=True
                )
            else:
                state = _bounded_state(
                    state=observation,
                    bounds=state_bounds
                )
                covariance = float(step["initial_covariance"])
            innovations[position] = innovation_z[position] = initial_innovation
        else:
            step = parameters(
                position,
                True,
                finite
            )
            decay = float(persistence ** step["elapsed"])
            if local_linear:
                transition = np.asarray(
                    a=[[1.0, step["level_step"]], [0.0, decay]],
                    dtype=np.float64
                )
                predicted_state = transition @ state
                predicted_covariance = _symmetric(covariance=transition @ covariance @ transition.T + step["process_covariance"])
            else:
                baseline_value = float(step["baseline"])
                baseline = baseline_value if np.isfinite(baseline_value) else state
                predicted_state = float(baseline + decay * (state - baseline))
                predicted_covariance = float(decay**2 * covariance + step["process_covariance"])
            if finite:
                (
                    state,
                    covariance,
                    innovations[position],
                    innovation_variances[position],
                    innovation_z[position],
                ) = _measurement_update_values(
                    predicted_state=predicted_state,
                    predicted_covariance=predicted_covariance,
                    observation=observation,
                    observation_variance=step["observation_variance"],
                    local_linear=local_linear,
                    huber_threshold=huber_threshold,
                    variance_floor=variance_floor,
                    identity=identity,
                    observation_matrix=observation_matrix
                )
            else:
                state, covariance = predicted_state, predicted_covariance
            if local_linear:
                covariance = _symmetric(covariance=covariance)
                covariance[np.diag_indices_from(covariance)] = np.maximum(
                    covariance.diagonal(),
                    variance_floor
                )
            else:
                state = _bounded_state(
                    state=state,
                    bounds=state_bounds
                )
                covariance = max(
                    float(covariance),
                    variance_floor
                )
        if check_finite and (
            not np.isfinite(state).all()
            or not np.isfinite(covariance).all()
            or (
                finite
                and not np.isnan(innovation_variances[position])
                and not np.isfinite(
                    [
                        innovations[position],
                        innovation_variances[position],
                        innovation_z[position],
                    ]
                ).all()
            )
        ):
            raise ValueError("State-space arithmetic produced nonfinite values.")
        states[position] = state
        covariances[position] = covariance
    return states, covariances, innovations, innovation_variances, innovation_z


def _supplied_values(
    value,
    index,
    *,
    name,
    lower=None,
    strict=False
):
    if isinstance(value, pd.Series):
        if not value.index.equals(other=index):
            raise ValueError(f"{name} must have identical index and order to values.")
        result = value.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
            copy=True
        )
    elif isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        result = np.full(
            shape=len(index),
            fill_value=float(value),
            dtype=np.float64
        )
        if lower is not None and (value <= lower if strict else value < lower):
            raise ValueError(f"{name} is outside its variance/time domain.")
    else:
        raise TypeError(f"{name} must be a numeric scalar or a pandas Series.")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite.")
    if lower is not None and np.any(a=result <= lower if strict else result < lower):
        raise ValueError(f"{name} is outside its variance/time domain.")
    return result


def _inputs(
    values,
    elapsed_steps,
    huber_threshold,
    variance_floor
):
    _aligned(values)
    observations = values.to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True
    )
    elapsed = _supplied_values(
        value=1.0 if elapsed_steps is None else elapsed_steps,
        index=values.index,
        name="elapsed_steps",
        lower=0.0,
        strict=True
    )
    threshold = (
        None
        if huber_threshold is None
        else positive_float(
            value=huber_threshold,
            field="huber_threshold"
        )
    )
    floor = positive_float(
        value=variance_floor,
        field="variance_floor"
    )
    return observations, elapsed, threshold, floor


def kalman_local_linear(
    values: pd.Series,
    *,
    level_process_variance,
    drift_process_variance,
    observation_variance,
    drift_persistence=1.0,
    elapsed_steps=None,
    initial_covariance=((1.0, 0.0), (0.0, 1.0)),
    huber_threshold=None,
    variance_floor=1e-12
) -> pd.DataFrame:
    """Filter supplied level observations with a damped local-linear state.

    Transition is [[1, elapsed_steps], [0, drift_persistence**elapsed_steps]];
    process covariance is diagonal with the two supplied transition variances.
    Noise inputs accept finite scalars or identically indexed Series. Process
    variances are nonnegative; observation variance and elapsed steps are positive.
    No extra elapsed-time scaling of process noise is performed. Persistence is
    in [0, 1]; initial_covariance is a finite symmetric PSD 2x2 matrix.

    Initialize at the first finite observation with drift zero and the supplied
    covariance, without a measurement update. Earlier rows and seed innovations
    are NaN. Later nonfinite observations perform prediction only; innovations
    remain NaN. Return all eight float64 columns, preserving every index row and
    order: level, drift, level_variance, level_drift_covariance, drift_variance,
    innovation, innovation_variance, innovation_z. Level/innovation use observation
    units; drift uses observation units per base step; variances use the respective
    squared units. Inputs remain unchanged and all recursive state is local.

    Huber clipping is opt-in in innovation-standard-deviation units. Joseph
    covariance updates are symmetrized and posterior diagonals floored at the
    explicit variance_floor (the seed covariance is retained). Clipping does not
    yield calibrated Gaussian posterior probabilities. Results at t use values[t];
    supplied noise estimates must already be available by t. No noise fitting,
    smoothing from future observations, timestamp/gap inference or I/O occurs.
    Arithmetic overflow/nonfinite state, covariance or update diagnostics raises
    ValueError rather than silently repairing observations.
    """
    observations, elapsed, threshold, floor = _inputs(
        values=values,
        elapsed_steps=elapsed_steps,
        huber_threshold=huber_threshold,
        variance_floor=variance_floor
    )
    persistence = probability(
        value=_finite_real(
            value=drift_persistence,
            field="drift_persistence"
        ),
        field="drift_persistence"
    )
    level_q = _supplied_values(
        value=level_process_variance,
        index=values.index,
        name="level_process_variance",
        lower=0.0
    )
    drift_q = _supplied_values(
        value=drift_process_variance,
        index=values.index,
        name="drift_process_variance",
        lower=0.0
    )
    noise = _supplied_values(
        value=observation_variance,
        index=values.index,
        name="observation_variance",
        lower=0.0,
        strict=True
    )
    initial = np.array(
        object=initial_covariance,
        dtype=np.float64,
        copy=True
    )
    if (
        initial.shape != (2, 2)
        or not np.isfinite(initial).all()
        or not np.array_equal(a1=initial, a2=initial.T)
        or np.any(a=np.linalg.eigvalsh(a=initial) < 0.0)
    ):
        raise ValueError("initial_covariance must be a finite symmetric PSD 2x2 matrix.")

    def parameters(
        position,
        started,
        finite
    ):
        if not started:
            return {"initial_covariance": initial}
        return {
            "elapsed": float(elapsed[position]),
            "level_step": float(elapsed[position]),
            "process_covariance": np.diag(v=[level_q[position], drift_q[position]]),
            "observation_variance": float(noise[position]),
        }

    state, covariance, innovation, innovation_variance, z = _state_space_values(
        observations=observations,
        parameters=parameters,
        local_linear=True,
        persistence=persistence,
        huber_threshold=threshold,
        variance_floor=floor,
        check_finite=True
    )
    return pd.DataFrame(
        data={
            "level": state[:, 0],
            "drift": state[:, 1],
            "level_variance": covariance[:, 0, 0],
            "level_drift_covariance": covariance[:, 0, 1],
            "drift_variance": covariance[:, 1, 1],
            "innovation": innovation,
            "innovation_variance": innovation_variance,
            "innovation_z": z,
        },
        index=values.index.copy(deep=True),
        dtype="float64"
    )


def kalman_mean_reverting(
    values: pd.Series,
    baseline,
    *,
    persistence,
    process_variance,
    observation_variance,
    elapsed_steps=None,
    initial_variance=1.0,
    huber_threshold=None,
    state_bounds=None,
    variance_floor=1e-12
) -> pd.DataFrame:
    """Filter a scalar state toward a supplied baseline, in observation units.

    Prediction is baseline[t] + persistence**elapsed_steps[t]*(state-baseline[t]);
    covariance prediction is persistence**(2*elapsed_steps[t])*variance + Q[t].
    The implementation squares the computed transition decay. Q is already the
    transition variance; no additional time scaling is inferred. Baseline, Q and R
    accept finite scalars or identically indexed Series; Q >= 0, R > 0. Persistence
    is in [0, 1], elapsed steps > 0 (default one) and initial_variance >= 0.

    The first finite observation seeds state and initial variance without updating;
    preceding outputs and seed innovations are NaN. Later nonfinite observations
    perform prediction only. Return float64 state, state_variance, innovation,
    innovation_variance and innovation_z, with unchanged row/index order. Variances
    are in squared observation units; innovation_z is dimensionless. There is no
    implicit log/variance transform, horizon scaling, baseline fitting or I/O.

    Huber clipping (standard-deviation units) and finite ordered state_bounds are
    opt-in; bounds apply to seed and subsequent states. Joseph variance updates are
    floored at variance_floor after each transition, retaining the supplied seed
    variance. Covariance under clipping is algorithmic uncertainty, not a guarantee
    of calibrated probabilities. Inputs are not modified; state is local to this
    call. Outputs at t include observations[t]; supplied baselines/noise must be
    available by t and any parameter estimation must respect training boundaries.
    Arithmetic overflow/nonfinite state, variance or update diagnostics raises
    ValueError rather than silently repairing observations.
    """
    observations, elapsed, threshold, floor = _inputs(
        values=values,
        elapsed_steps=elapsed_steps,
        huber_threshold=huber_threshold,
        variance_floor=variance_floor
    )
    persistence = probability(
        value=_finite_real(
            value=persistence,
            field="persistence"
        ),
        field="persistence"
    )
    baseline_values = _supplied_values(
        value=baseline,
        index=values.index,
        name="baseline"
    )
    process = _supplied_values(
        value=process_variance,
        index=values.index,
        name="process_variance",
        lower=0.0
    )
    noise = _supplied_values(
        value=observation_variance,
        index=values.index,
        name="observation_variance",
        lower=0.0,
        strict=True
    )
    initial = finite_non_negative(
        value=initial_variance,
        field="initial_variance"
    )
    bounds = None
    if state_bounds is not None:
        try:
            lower, upper = state_bounds
        except (TypeError, ValueError) as exc:
            raise ValueError("state_bounds must be a finite ordered pair.") from exc
        if (
            any(
                isinstance(v, (bool, np.bool_))
                or not isinstance(v, Real)
                or not np.isfinite(v)
                for v in (lower, upper)
            )
            or lower >= upper
        ):
            raise ValueError("state_bounds must be a finite ordered pair.")
        bounds = float(lower), float(upper)

    def parameters(
        position,
        started,
        finite
    ):
        if not started:
            return {"initial_covariance": initial}
        return {
            "elapsed": float(elapsed[position]),
            "baseline": float(baseline_values[position]),
            "process_covariance": float(process[position]),
            "observation_variance": float(noise[position]),
        }

    state, covariance, innovation, innovation_variance, z = _state_space_values(
        observations=observations,
        parameters=parameters,
        local_linear=False,
        persistence=persistence,
        huber_threshold=threshold,
        variance_floor=floor,
        state_bounds=bounds,
        check_finite=True
    )
    return pd.DataFrame(
        data={
            "state": state[:, 0],
            "state_variance": covariance[:, 0, 0],
            "innovation": innovation,
            "innovation_variance": innovation_variance,
            "innovation_z": z,
        },
        index=values.index.copy(deep=True),
        dtype="float64"
    )


__all__ = ["kalman_local_linear", "kalman_mean_reverting"]
