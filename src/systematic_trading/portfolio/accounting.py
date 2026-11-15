"""Bar-based P&L accounting for supplied end-of-bar weight vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Literal

import numpy as np
import pandas as pd

from ..backtesting.costs import _turnover_cost_values
from ..features._validation import _validate_boolean_parameter, finite_non_negative
from .weights import _gross_exposure_values, _weight_turnover_values

_MissingReturns = Literal["raise", "raise_if_exposed", "fill_zero"]
_MISSING_RETURN_POLICIES = {"raise", "raise_if_exposed", "fill_zero"}


@dataclass(frozen=True)
class PortfolioPnL:
    """Bar-level return components and terminal state from unit initial equity.

    Each output shares the supplied observation axis. Bankruptcy is recorded
    as a zero-based position. Turnover is two-sided. Costs and returns are
    fractions of pre-bar equity.
    """

    applied_weights: pd.DataFrame
    turnover: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    net_returns: pd.Series
    equity: pd.Series
    bankruptcy_position: int | None
    terminal_open_exposure: float
    terminal_liquidation_turnover: float


def _validate_missing_return_policy(policy: str) -> None:
    if policy not in _MISSING_RETURN_POLICIES:
        raise ValueError(f"missing_return_policy must be one of {_MISSING_RETURN_POLICIES}.")


def _portfolio_gross_return(
    returns: pd.Series,
    *,
    held_weights: pd.Series,
    missing_return_policy: str,
    observation: Hashable
) -> float:
    missing = returns.isna()
    if bool(missing.any()):
        if missing_return_policy == "raise":
            assets = [str(asset) for asset in returns.index[missing][:5]]
            raise ValueError(f"Missing portfolio returns encountered at {observation}: {assets}")
        if missing_return_policy == "raise_if_exposed":
            exposed_missing = missing & held_weights.ne(other=0.0)
            if bool(exposed_missing.any()):
                assets = [str(asset) for asset in returns.index[exposed_missing][:5]]
                raise ValueError(
                    "Missing portfolio returns encountered while positions were open at "
                    f"{observation}: {assets}"
                )
        returns = returns.fillna(value=0.0)

    gross = float((held_weights * returns).sum())
    if not np.isfinite(gross):
        raise ValueError(f"Non-finite portfolio gross return at {observation}.")
    return max(
        gross,
        -1.0
    )


def _charge_turnover(
    gross_return: float,
    *,
    turnover: float,
    cost_rate: float
) -> tuple[float, float]:
    charge = _turnover_cost_values(
        turnover=turnover,
        rate=cost_rate
    )
    available = max(
        1.0 + gross_return,
        0.0
    )
    cost = min(
        float(charge),
        available
    )
    net = float(gross_return - cost)
    return cost, net


def _advance_portfolio_equity(
    equity: float,
    *,
    net_return: float
) -> float:
    return equity * max(
        1.0 + net_return,
        0.0
    )


def _portfolio_pnl_values(
    *,
    desired_weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    missing_return_policy: str,
    cost_rate: float,
    liquidate_at_end: bool
) -> PortfolioPnL:
    if cost_rate < 0.0:
        raise ValueError("combined portfolio turnover cost must be >= 0.")
    _validate_missing_return_policy(policy=missing_return_policy)
    index = desired_weights.index
    assets = desired_weights.columns
    applied = pd.DataFrame(
        data=0.0,
        index=index,
        columns=assets,
        dtype=float
    )
    turnover = pd.Series(
        data=0.0,
        index=index,
        name="turnover",
        dtype=float
    )
    gross = pd.Series(
        data=0.0,
        index=index,
        name="gross_returns",
        dtype=float
    )
    costs = pd.Series(
        data=0.0,
        index=index,
        name="costs",
        dtype=float
    )
    net = pd.Series(
        data=0.0,
        index=index,
        name="net_returns",
        dtype=float
    )
    equity_curve = pd.Series(
        data=1.0,
        index=index,
        name="equity",
        dtype=float
    )

    flat = pd.Series(
        data=0.0,
        index=assets,
        dtype=float
    )
    previous = flat
    equity = 1.0
    bankruptcy_position = None
    terminal_liquidation_turnover = 0.0

    for position, observation in enumerate(iterable=index):
        if bankruptcy_position is not None:
            equity_curve.iloc[position:] = 0.0
            break

        gross_return = _portfolio_gross_return(
            returns=asset_returns.iloc[position],
            held_weights=previous,
            missing_return_policy=missing_return_policy,
            observation=observation
        )
        close_at_end = liquidate_at_end and position == len(index) - 1
        actual = (
            flat
            if close_at_end or gross_return <= -1.0
            else desired_weights.iloc[position]
        )
        row_turnover = _weight_turnover_values(
            weights=actual,
            previous_weights=previous
        )
        if not np.isfinite(row_turnover):
            raise ValueError(f"Non-finite portfolio turnover at {observation}.")
        if close_at_end:
            terminal_liquidation_turnover = row_turnover
        cost, net_return = _charge_turnover(
            gross_return=gross_return,
            turnover=row_turnover,
            cost_rate=cost_rate
        )

        if net_return <= -1.0:
            if gross_return > -1.0 and not actual.eq(other=0.0).all():
                row_turnover += _gross_exposure_values(weights=actual)
                if not np.isfinite(row_turnover):
                    raise ValueError(f"Non-finite portfolio turnover at {observation}.")
                cost, _ = _charge_turnover(
                    gross_return=gross_return,
                    turnover=row_turnover,
                    cost_rate=cost_rate
                )
            net_return = -1.0
            actual = flat
            bankruptcy_position = position

        equity = _advance_portfolio_equity(
            equity=equity,
            net_return=net_return
        )
        if not np.isfinite(equity):
            raise ValueError(f"Non-finite portfolio equity at {observation}.")
        if equity <= 0.0:
            bankruptcy_position = position

        applied.iloc[position] = actual
        turnover.iloc[position] = row_turnover
        gross.iloc[position] = gross_return
        costs.iloc[position] = cost
        net.iloc[position] = net_return
        equity_curve.iloc[position] = equity
        previous = actual

    terminal_open_exposure = (
        _gross_exposure_values(weights=applied.iloc[-1]) if not applied.empty else 0.0
    )
    return PortfolioPnL(
        applied_weights=applied,
        turnover=turnover,
        gross_returns=gross,
        costs=costs,
        net_returns=net,
        equity=equity_curve,
        bankruptcy_position=bankruptcy_position,
        terminal_open_exposure=terminal_open_exposure,
        terminal_liquidation_turnover=terminal_liquidation_turnover
    )


def _float_panel(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("weight and return panels must be pandas DataFrames.")
    if not frame.columns.is_unique:
        raise ValueError("asset labels must be unique.")
    if len(frame.select_dtypes(include=["complex"]).columns):
        raise ValueError("weight and return panels must be real-valued.")
    return frame.astype(dtype=float)


def portfolio_pnl(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    *,
    cost_per_turnover: float = 0.0,
    slippage_per_turnover: float = 0.0,
    missing_return_policy: _MissingReturns = "raise_if_exposed",
    liquidate_at_end: bool = False
) -> PortfolioPnL:
    """Account for a supplied sequence of end-of-bar portfolio weights.

    Parameters
    ----------
    weights, asset_returns : pandas.DataFrame
        Weights as equity fractions and simple asset returns. Both frames
        must have equal observation and asset axes, in caller-supplied order.
        Weights must be finite. Nonfinite returns are missing.
    cost_per_turnover, slippage_per_turnover : float
        Nonnegative linear return costs per unit of two-sided turnover.
    missing_return_policy : {"raise", "raise_if_exposed", "fill_zero"}
        Raise for any missing return, raise only when the prior weight is
        nonzero, or explicitly use zero for every missing return.
    liquidate_at_end : bool
        Use zero end-of-bar weights on the final row and include the closing
        turnover and its costs.

    Returns
    -------
    PortfolioPnL
        Starts flat at unit equity. At row t, weights held after row t-1
        earn row t returns. Changes to row t weights incur row t costs.
        Gross and net losses stop at -100%. Costs are capped at available
        equity. Bankruptcy flattens positions and stops later accounting.
    """
    desired = _float_panel(frame=weights)
    returns = _float_panel(frame=asset_returns)
    if not desired.index.equals(other=returns.index) or not desired.columns.equals(other=returns.columns):
        raise ValueError("weights and asset_returns must have identical axes.")
    if not np.isfinite(desired.to_numpy()).all():
        raise ValueError("weights must be finite.")

    cost = finite_non_negative(
        value=cost_per_turnover,
        field="cost_per_turnover"
    )
    slippage = finite_non_negative(
        value=slippage_per_turnover,
        field="slippage_per_turnover"
    )
    cost_rate = cost + slippage
    if not np.isfinite(cost_rate):
        raise ValueError("combined portfolio turnover cost must be finite.")
    liquidate = _validate_boolean_parameter(value=liquidate_at_end, name="liquidate_at_end")
    return _portfolio_pnl_values(
        desired_weights=desired,
        asset_returns=returns.where(cond=np.isfinite(returns)),
        missing_return_policy=missing_return_policy,
        cost_rate=cost_rate,
        liquidate_at_end=liquidate
    )


def _weight_transition_counts(
    weights: pd.DataFrame,
    *,
    tolerance: float
) -> dict[str, int]:
    previous = weights.shift(periods=1).fillna(value=0.0)
    absolute_change = (weights - previous).abs()
    position_changes = int(absolute_change.gt(other=tolerance).sum().sum())
    rebalances = int(absolute_change.sum(axis=1).gt(other=tolerance).sum())
    active_previous = previous.where(
        cond=previous.abs().gt(other=tolerance),
        other=0.0
    )
    active_current = weights.where(
        cond=weights.abs().gt(other=tolerance),
        other=0.0
    )
    previous_sign = np.sign(active_previous)
    current_sign = np.sign(active_current)
    trades = int((current_sign - previous_sign).abs().sum().sum())
    return {
        "position_change_count": position_changes,
        "rebalance_count": rebalances,
        "discrete_trade_count": trades,
    }


def weight_transition_counts(
    weights: pd.DataFrame,
    *,
    tolerance: float = 1e-12
) -> dict[str, int]:
    """Count asset changes, rebalances and entry/exit legs over a weight path.

    Parameters
    ----------
    weights : pandas.DataFrame
        Finite end-of-bar asset weights in caller-supplied row order. The
        implied starting position is flat.
    tolerance : float
        Nonnegative threshold in weight units for changes and active positions.

    Returns
    -------
    dict[str, int]
        Position changes count resizes. Rebalances count bars whose total
        turnover exceeds tolerance. Discrete trades count entries and exits,
        with a sign flip counting both legs.
    """
    values = _float_panel(frame=weights)
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("weights must be finite.")
    threshold = finite_non_negative(
        value=tolerance,
        field="tolerance"
    )
    return _weight_transition_counts(
        weights=values,
        tolerance=threshold
    )
