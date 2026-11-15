"""Statistics with explicit return conventions and annualization parameters."""

from .metrics import (
    equity_curve_from_returns,
    max_drawdown,
    annualized_return,
    annualized_volatility,
    sharpe_ratio,
    downside_volatility,
    sortino_ratio,
    calmar_ratio,
    profit_factor,
    hit_rate,
    turnover_stats,
    cost_attribution,
)

from .paths import drawdown_path, drawup_path
from .diagnostics import (
    regression_metrics,
    residual_autocorrelation,
    stress_transaction_costs,
)

__all__ = [
    "drawdown_path",
    "drawup_path",
    "equity_curve_from_returns",
    "max_drawdown",
    "annualized_return",
    "annualized_volatility",
    "sharpe_ratio",
    "downside_volatility",
    "sortino_ratio",
    "calmar_ratio",
    "profit_factor",
    "hit_rate",
    "turnover_stats",
    "cost_attribution",
]
__all__ += [
    "regression_metrics",
    "residual_autocorrelation",
    "stress_transaction_costs",
]
