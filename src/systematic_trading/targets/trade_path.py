"""Future trade targets from completed lifecycle fills and excursions."""

from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isclose
from typing import TypeVar

import numpy as np
import pandas as pd

from ..backtesting.costs import trade_pnl
from ..backtesting.lifecycle import TradeLifecycle, _directional_distance
from ..features._validation import _finite_real, non_negative_int, positive_float

_ExitReasons = TypeVar(
    "_ExitReasons",
    str,
    pd.Series
)


@dataclass(frozen=True)
class TradePathTargets:
    """Realized return in R, target-first label and excursion targets."""

    gross_r: float
    realized_r: float
    transaction_cost_r: float
    target_before_stop: int | None
    mfe_r: float
    mae_r: float
    label_position: int


def _target_hit_values(reasons: _ExitReasons) -> bool | pd.Series:
    return reasons == "take_profit"


def trade_path_targets(
    lifecycle: TradeLifecycle,
    *,
    commission_per_turnover: float = 0.0,
    entry_slippage: float = 0.0,
    exit_slippage: float | None = None
) -> TradePathTargets:
    """Derive ex-post targets from a completed trade lifecycle.

    Parameters
    ----------
    lifecycle : TradeLifecycle
        Result of simulate_trade_lifecycle with entry metadata, ordered
        fills covering the original position, and completed-bar excursions.
    commission_per_turnover : float, default=0.0
        Linear commission per unit of turnover, charged on entry and exit.
    entry_slippage, exit_slippage : float
        Adverse price fractions in [0, 1). The exit rate applies uniformly
        to all fills and defaults to the entry rate.

    Returns
    -------
    TradePathTargets
        Gross and net realized R and transaction cost in R. One R is the
        initial stop distance. MFE is nonnegative and MAE nonpositive,
        using completed bars and the known exit fill prices. The binary
        label is 1 for the full take-profit exit and 0 for a stop, timeout
        or full exit through partials. It is None when no target was set.
        Labels become available at the last exit row. Use that position to
        purge overlaps with evaluation windows and keep targets outside
        the model inputs.

    Notes
    -----
    With a common entry and a single slippage rate across exit fills, the
    weighted mean exit price preserves the linear return and commission
    arithmetic. This function consumes no OHLC data or future observations
    beyond the supplied lifecycle.
    """
    if not isinstance(lifecycle, TradeLifecycle):
        raise TypeError("lifecycle must be a TradeLifecycle.")
    if (
        lifecycle.side not in ("long", "short")
        or lifecycle.entry_position is None
        or lifecycle.entry_price is None
        or lifecycle.initial_risk_distance is None
        or not lifecycle.exits
    ):
        raise ValueError("A completed lifecycle with entry metadata and exit fills is required.")

    side = lifecycle.side
    is_short = side == "short"
    entry = positive_float(
        value=lifecycle.entry_price,
        field="entry_price"
    )
    risk = positive_float(
        value=lifecycle.initial_risk_distance,
        field="initial_risk_distance"
    )
    position = non_negative_int(
        value=lifecycle.entry_position,
        field="entry_position"
    )
    mfe = _finite_real(
        value=lifecycle.max_favorable_r,
        field="max_favorable_r"
    )
    mae = _finite_real(
        value=lifecycle.max_adverse_r,
        field="max_adverse_r"
    )
    if mfe < 0.0 or mae > 0.0:
        raise ValueError("Lifecycle excursions must be nonnegative MFE and nonpositive MAE.")

    fractions = []
    weighted_prices = []
    for fill in lifecycle.exits:
        fill_position = non_negative_int(
            value=fill.position,
            field="exit position"
        )
        if fill_position < position:
            raise ValueError("Lifecycle exits must be ordered and at or after the entry.")
        position = fill_position
        price = positive_float(
            value=fill.price,
            field="exit price"
        )
        fraction = positive_float(
            value=fill.fraction,
            field="exit fraction"
        )
        fractions.append(fraction)
        weighted_prices.append(price * fraction)
        exit_r = (
            _directional_distance(
                price=price,
                reference=entry,
                is_short=is_short
            )
            / risk
        )
        mfe = max(
            mfe,
            exit_r
        )
        mae = min(
            mae,
            exit_r
        )
    total_fraction = fsum(fractions)
    if not isclose(
        a=total_fraction,
        b=1.0,
        abs_tol=1e-12,
        rel_tol=0.0
    ):
        raise ValueError("Lifecycle fills must close the entire original position.")
    if not np.isfinite(mfe) or not np.isfinite(mae):
        raise ValueError("Trade excursions must be finite in the supplied risk units.")

    pnl = trade_pnl(
        entry_price=entry,
        exit_price=fsum(weighted_prices) / total_fraction,
        side=side,
        commission_per_turnover=commission_per_turnover,
        entry_slippage=entry_slippage,
        exit_slippage=exit_slippage,
        risk_distance=risk
    )
    target = None
    if lifecycle.take_profit_price is not None:
        target = int(_target_hit_values(reasons=lifecycle.exits[-1].reason))
    assert (
        pnl.gross_r is not None
        and pnl.net_r is not None
        and pnl.transaction_cost_r is not None
    )
    return TradePathTargets(
        gross_r=pnl.gross_r,
        realized_r=pnl.net_r,
        transaction_cost_r=pnl.transaction_cost_r,
        target_before_stop=target,
        mfe_r=mfe,
        mae_r=mae,
        label_position=position
    )
