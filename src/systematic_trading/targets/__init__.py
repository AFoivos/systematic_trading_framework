"""Future-derived labels with explicit horizons and caller-supplied calibration."""

from .barrier_labels import triple_barrier_outcomes
from .barriers import BarrierTouch, first_barrier_touch, resolve_barrier_tie
from .labels import quantile_labels, threshold_labels
from .returns import forward_return, forward_return_from_returns
from .trade_path import TradePathTargets, trade_path_targets
from .volatility import future_realized_volatility

from .scaling import (
    volatility_normalized_return,
    risk_adjusted_return,
    r_multiple_return,
    downside_adjusted_return,
)
from .excursions import future_mfe, future_mae, mfe_mae_score, future_range
from .path import future_trend_slope, future_path_efficiency
from .benchmark import excess_return, residual_return

__all__ = [
    "BarrierTouch",
    "first_barrier_touch",
    "resolve_barrier_tie",
    "triple_barrier_outcomes",
    "TradePathTargets",
    "trade_path_targets",
    "downside_adjusted_return",
    "excess_return",
    "forward_return",
    "forward_return_from_returns",
    "future_mae",
    "future_mfe",
    "future_path_efficiency",
    "future_range",
    "future_realized_volatility",
    "future_trend_slope",
    "mfe_mae_score",
    "quantile_labels",
    "r_multiple_return",
    "residual_return",
    "risk_adjusted_return",
    "threshold_labels",
    "volatility_normalized_return",
]
