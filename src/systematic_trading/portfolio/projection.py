"""Joint projection onto portfolio weight and exposure constraints."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from ..features._validation import _finite_real, finite_non_negative
from .constraints import _weight_bounds
from .weights import (
    _aligned_weight_pair,
    _finite_weights,
    _gross_exposure_values,
    _net_exposure_values,
    _weight_turnover_values,
)

_FEASIBILITY_TOLERANCE = 1e-8


def _squared_weight_distance(
    weights: np.ndarray,
    reference: np.ndarray,
    *,
    scale: float = 0.5
) -> float:
    difference = weights - reference
    return scale * float(difference @ difference)


def _minimize_with_weight_constraints(
    objective: Callable[[np.ndarray], float],
    *,
    initial_weights: np.ndarray,
    assets: pd.Index,
    min_weight: float,
    max_weight: float,
    max_gross_leverage: float | None = None,
    target_net_exposure: float | None = None,
    previous_weights: np.ndarray | None = None,
    turnover_limit: float | None = None,
    asset_to_group: Mapping[Hashable, str] | None = None,
    group_max_exposure: Mapping[str, float] | None = None,
    stringify_labels: bool = False,
    projection_target: np.ndarray | None = None
) -> Any:
    try:
        from scipy.optimize import minimize
    except ImportError as error:
        raise ImportError("Joint portfolio projection requires the optimization extra.") from error

    equalities: list[Callable[[np.ndarray], float]] = []
    inequalities: list[Callable[[np.ndarray], float]] = []
    if target_net_exposure is not None:

        def net_residual(weights: np.ndarray) -> float:
            return float(_net_exposure_values(weights=weights) - target_net_exposure)

        equalities.append(net_residual)
    if max_gross_leverage is not None:

        def gross_residual(weights: np.ndarray) -> float:
            return float(max_gross_leverage - _gross_exposure_values(weights=weights))

        inequalities.append(gross_residual)
    if turnover_limit is not None and previous_weights is not None:

        def turnover_residual(weights: np.ndarray) -> float:
            turnover = _weight_turnover_values(
                weights=weights,
                previous_weights=previous_weights
            )
            return float(turnover_limit - turnover)

        inequalities.append(turnover_residual)
    group_limits: list[tuple[np.ndarray, float]] = []
    if group_max_exposure and asset_to_group:
        for group, cap in group_max_exposure.items():
            positions = [
                position
                for position, asset in enumerate(iterable=assets)
                if asset_to_group.get(str(asset) if stringify_labels else asset)
                == group
            ]
            if positions:
                indices = np.asarray(
                    a=positions,
                    dtype=int
                )
                group_limits.append((indices, cap))
                residual = _group_residual(
                    positions=indices,
                    cap=cap
                )
                inequalities.append(residual)

    constraints = [
        {"type": kind, "fun": residual}
        for kind, residuals in (("eq", equalities), ("ineq", inequalities))
        for residual in residuals
    ]
    number_of_assets = len(assets)
    bounds: list[tuple[float, float | None]] = [
        (min_weight, max_weight) for _ in assets
    ]
    start = initial_weights
    solve_objective = objective
    gradient = None
    if projection_target is not None:
        start, constraints, extra_bounds = _linearized_projection_constraints(
            weights=initial_weights,
            target_net_exposure=target_net_exposure,
            gross_limit=max_gross_leverage,
            previous_weights=previous_weights,
            turnover_limit=turnover_limit,
            group_limits=group_limits
        )
        bounds.extend(extra_bounds)

        def lifted_objective(parameters: np.ndarray) -> float:
            return objective(parameters[:number_of_assets])

        def lifted_gradient(parameters: np.ndarray) -> np.ndarray:
            derivatives = np.zeros_like(a=parameters)
            derivatives[:number_of_assets] = (
                parameters[:number_of_assets] - projection_target
            )
            return derivatives

        solve_objective = lifted_objective
        gradient = lifted_gradient

    result = minimize(
        fun=solve_objective,
        x0=start,
        method="SLSQP",
        jac=gradient,
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 300,
            "ftol": 1e-13 if projection_target is not None else 1e-9,
            "disp": False,
        }
    )
    if projection_target is not None:
        candidate = result.x[:number_of_assets]
        feasible = (
            np.isfinite(candidate).all()
            and (candidate >= min_weight - _FEASIBILITY_TOLERANCE).all()
            and (candidate <= max_weight + _FEASIBILITY_TOLERANCE).all()
            and all(
                abs(residual(candidate)) <= _FEASIBILITY_TOLERANCE
                for residual in equalities
            )
            and all(
                residual(candidate) >= -_FEASIBILITY_TOLERANCE
                for residual in inequalities
            )
        )
        if not result.success or not feasible:
            raise ValueError(
                "Joint weight projection failed to find a feasible optimum. "
                f"Solver message: {result.message}"
            )
        result.x = candidate
    return result


def _group_residual(
    positions: np.ndarray,
    cap: float
) -> Callable[[np.ndarray], float]:
    def residual(weights: np.ndarray) -> float:
        return float(cap - _gross_exposure_values(weights=weights[positions]))

    return residual


def _linearized_projection_constraints(
    weights: np.ndarray,
    *,
    target_net_exposure: float | None,
    gross_limit: float | None,
    previous_weights: np.ndarray | None,
    turnover_limit: float | None,
    group_limits: list[tuple[np.ndarray, float]]
) -> tuple[np.ndarray, list[dict[str, Any]], list[tuple[float, None]]]:
    """Represent upper bounds on absolute exposures with nonnegative slack variables."""
    count = len(weights)
    positions = np.arange(count)
    blocks = []
    if gross_limit is not None or group_limits:
        exposure_caps = list(group_limits)
        if gross_limit is not None:
            exposure_caps.append((positions, gross_limit))
        blocks.append((np.zeros_like(a=weights), exposure_caps))
    if previous_weights is not None and turnover_limit is not None:
        blocks.append((previous_weights, [(positions, turnover_limit)]))

    parameter_count = count * (1 + len(blocks))
    constraint_count = sum(2 * count + len(caps) for _, caps in blocks)
    matrix = np.zeros(shape=(constraint_count, parameter_count))
    offset = np.zeros(shape=constraint_count)
    initial_parts = [weights]
    row = 0
    for block_number, (reference, caps) in enumerate(
        iterable=blocks,
        start=1
    ):
        auxiliary_columns = block_number * count + positions
        upper_rows = row + positions
        lower_rows = row + count + positions
        matrix[upper_rows, positions] = -1.0
        matrix[lower_rows, positions] = 1.0
        matrix[upper_rows, auxiliary_columns] = 1.0
        matrix[lower_rows, auxiliary_columns] = 1.0
        offset[upper_rows] = reference
        offset[lower_rows] = -reference
        row += 2 * count

        for group_positions, cap in caps:
            matrix[row, auxiliary_columns[group_positions]] = -1.0
            offset[row] = cap
            row += 1
        initial_parts.append(np.abs(weights - reference))

    constraints: list[dict[str, Any]] = []
    if target_net_exposure is not None:
        net_gradient = np.zeros(shape=parameter_count)
        net_gradient[:count] = 1.0
        constraints.append(
            {
                "type": "eq",
                "fun": lambda parameters: _net_exposure_values(weights=parameters[:count])
                - target_net_exposure,
                "jac": lambda parameters: net_gradient,
            }
        )
    if constraint_count:
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda parameters: matrix @ parameters + offset,
                "jac": lambda parameters: matrix,
            }
        )
    extra_bounds = [(0.0, None)] * (parameter_count - count)
    return np.concatenate(initial_parts), constraints, extra_bounds


def project_weights(
    weights: pd.Series,
    *,
    min_weight: float,
    max_weight: float,
    max_gross_leverage: float | None = None,
    target_net_exposure: float | None = None,
    previous_weights: pd.Series | None = None,
    turnover_limit: float | None = None,
    asset_to_group: Mapping[Hashable, str] | None = None,
    group_max_exposure: Mapping[str, float] | None = None
) -> pd.Series:
    """Find the closest weight vector satisfying all supplied constraints.

    Parameters
    ----------
    weights : pandas.Series
        Proposed finite weights with nonempty unique asset labels.
    min_weight, max_weight : float
        Finite lower and upper bounds on each asset weight.
    max_gross_leverage : float, optional
        Limit on the sum of absolute weights.
    target_net_exposure : float, optional
        Required signed sum of the weights.
    previous_weights : pandas.Series, optional
        Previous weights with identical asset labels and order.
    turnover_limit : float, optional
        Limit on the sum of absolute changes from previous_weights, which
        must be supplied when this constraint is active.
    asset_to_group : mapping, optional
        Maps original asset labels to group labels.
    group_max_exposure : mapping, optional
        Limits on absolute weights summed within each named group. Supply
        asset_to_group when any group limit is active.

    Returns
    -------
    pandas.Series
        Weights minimizing half the sum of squared deviations from the
        proposal. Preserves the input index and name. Requires optional
        SciPy. Absolute-exposure limits use linear constraints on auxiliary
        variables. Raises ValueError for infeasible constraints, solver
        failure or violations larger than 1e-8 in weight units.
    """
    previous = None
    if previous_weights is None:
        target = _finite_weights(weights=weights)
    else:
        target, previous = _aligned_weight_pair(
            weights=weights,
            previous_weights=previous_weights
        )
    if target.empty:
        raise ValueError("weights must be nonempty.")
    lower, upper = _weight_bounds(
        min_weight=min_weight,
        max_weight=max_weight
    )
    if max_gross_leverage is not None:
        max_gross_leverage = finite_non_negative(
            value=max_gross_leverage,
            field="max_gross_leverage"
        )
    if target_net_exposure is not None:
        target_net_exposure = _finite_real(
            value=target_net_exposure,
            field="target_net_exposure"
        )
    if turnover_limit is not None:
        turnover_limit = finite_non_negative(
            value=turnover_limit,
            field="turnover_limit"
        )
        if previous_weights is None:
            raise ValueError("turnover_limit requires previous_weights.")
    if group_max_exposure and asset_to_group is None:
        raise ValueError("group_max_exposure requires asset_to_group.")
    group_caps = {
        group: finite_non_negative(
            value=cap,
            field=f"group_max_exposure[{group!r}]"
        )
        for group, cap in (group_max_exposure or {}).items()
    }
    proposal = target.to_numpy()

    def objective(candidate: np.ndarray) -> float:
        return _squared_weight_distance(
            weights=candidate,
            reference=proposal
        )

    result = _minimize_with_weight_constraints(
        objective=objective,
        initial_weights=proposal.copy(),
        assets=target.index,
        min_weight=lower,
        max_weight=upper,
        max_gross_leverage=max_gross_leverage,
        target_net_exposure=target_net_exposure,
        previous_weights=previous.to_numpy() if previous is not None else None,
        turnover_limit=turnover_limit,
        asset_to_group=asset_to_group,
        group_max_exposure=group_caps,
        projection_target=proposal
    )
    return pd.Series(
        data=result.x,
        index=target.index,
        name=target.name
    )
