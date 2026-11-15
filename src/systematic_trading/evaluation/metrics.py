"""Return, drawdown, turnover, and cost statistics for supplied observations."""

from __future__ import annotations

from .paths import _relative_path

import numpy as np
import pandas as pd


def equity_curve_from_returns(returns: pd.Series) -> pd.Series:
    """
    Compound simple returns from unit capital, treating missing returns as zero. Once a
    return makes capital non-positive or non-finite, keep all subsequent equity values
    at zero.
    """
    rets = returns.astype(dtype=float).fillna(value=0.0)
    values: list[float] = []
    capital = 1.0
    bankrupt = False
    for value in rets.to_numpy(dtype=float):
        if bankrupt:
            values.append(0.0)
            continue
        factor = 1.0 + float(value)
        if not np.isfinite(factor) or factor <= 0.0:
            capital = 0.0
            bankrupt = True
        else:
            capital *= factor
        values.append(float(capital))
    equity = pd.Series(
        data=values,
        index=rets.index,
        dtype=float
    )
    equity.name = "equity"
    return equity


def max_drawdown(equity: pd.Series) -> float:
    """
    Return the most negative equity-to-running-peak drawdown. Running peaks are floored
    at the initial unit capital; an empty equity series returns zero.
    """
    if equity.empty:
        return 0.0
    return float(
        _relative_path(
            values=equity.astype(dtype=float),
            direction="down",
            initial_reference=1.0
        ).min()
    )


def annualized_return(
    returns: pd.Series,
    periods_per_year: int = 252
) -> float:
    """
    Annualize compounded simple returns using the number of non-missing observations and
    periods_per_year. Return zero for no observations and NaN when terminal capital is
    non-positive.
    """
    rets = returns.dropna().astype(dtype=float)
    if rets.empty:
        return 0.0
    cumulative = float((1.0 + rets).prod())
    if cumulative <= 0:
        return float("nan")
    return float(cumulative ** (periods_per_year / len(rets)) - 1.0)


def annualized_volatility(
    returns: pd.Series,
    periods_per_year: int = 252
) -> float:
    """
    Scale the sample standard deviation of non-missing returns by
    sqrt(periods_per_year). Fewer than two observations return zero.
    """
    rets = returns.dropna().astype(dtype=float)
    if len(rets) < 2:
        return 0.0
    return float(rets.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: pd.Series,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0
) -> float:
    """
    Return annualized mean excess return divided by sample return volatility. Convert
    the annual risk-free rate to a per-observation compounded rate; insufficient data or
    zero/non-finite volatility returns zero.
    """
    rets = returns.dropna().astype(dtype=float)
    if len(rets) < 2:
        return 0.0
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")
    if risk_free_rate <= -1.0:
        raise ValueError("risk_free_rate must be greater than -1.")
    period_risk_free = (1.0 + float(risk_free_rate)) ** (
        1.0 / float(periods_per_year)
    ) - 1.0
    excess = rets - period_risk_free
    volatility = float(excess.std(ddof=1))
    if not np.isfinite(volatility) or volatility <= 0.0:
        return 0.0
    return float(np.sqrt(float(periods_per_year)) * excess.mean() / volatility)


def downside_volatility(
    returns: pd.Series,
    periods_per_year: int = 252,
    minimum_acceptable_return: float = 0.0
) -> float:
    """
    Annualize the root mean squared shortfall below minimum_acceptable_return. The
    threshold is per observation, and observations above it contribute zero; missing
    returns are excluded.
    """
    rets = returns.dropna().astype(dtype=float)
    if rets.empty:
        return 0.0
    downside = np.minimum(
        rets - minimum_acceptable_return,
        0.0
    )
    if downside.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(a=downside**2)) * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    periods_per_year: int = 252,
    minimum_acceptable_return: float = 0.0
) -> float:
    """
    Divide annualized arithmetic mean return above the per-observation minimum by
    downside volatility. Return zero when there are no observations or no downside
    volatility.
    """
    rets = returns.dropna().astype(dtype=float)
    if rets.empty:
        return 0.0
    excess_mean = float((rets - float(minimum_acceptable_return)).mean())
    down_vol = downside_volatility(
        returns=rets,
        periods_per_year=periods_per_year,
        minimum_acceptable_return=minimum_acceptable_return
    )
    annualized_excess = excess_mean * float(periods_per_year)
    return float(annualized_excess / down_vol) if down_vol > 0 else 0.0


def calmar_ratio(
    returns: pd.Series,
    periods_per_year: int = 252
) -> float:
    """
    Divide geometrically annualized return by the absolute maximum drawdown of
    compounded unit equity. Return zero when there is no negative drawdown.
    """
    ann_ret = annualized_return(
        returns=returns,
        periods_per_year=periods_per_year
    )
    mdd = max_drawdown(equity=equity_curve_from_returns(returns=returns))
    return float(ann_ret / abs(mdd)) if mdd < 0 else 0.0


def profit_factor(returns: pd.Series) -> float:
    """
    Divide the sum of positive returns by the absolute sum of negative returns. Return
    infinity for gains without losses, and zero for empty or all-zero input.
    """
    rets = returns.dropna().astype(dtype=float)
    if rets.empty:
        return 0.0
    gross_profit = float(rets[rets > 0].sum())
    gross_loss = float((-rets[rets < 0]).sum())
    if gross_loss <= 0:
        return float("inf") if gross_profit > 0.0 else 0.0
    return float(gross_profit / gross_loss)


def hit_rate(returns: pd.Series) -> float:
    """
    Return the fraction of strictly positive observations among non-zero, non-missing
    returns. Flat observations are excluded; no active observations returns zero.
    """
    rets = returns.dropna().astype(dtype=float)
    if rets.empty:
        return 0.0
    active = rets[rets != 0.0]
    if active.empty:
        return 0.0
    return float((active > 0.0).mean())


def turnover_stats(turnover: pd.Series | None) -> dict[str, float]:
    """
    Return mean and summed turnover after excluding missing values. Missing or empty
    turnover produces zero for both statistics; units are inherited from the supplied
    series.
    """
    if turnover is None:
        return {"avg_turnover": 0.0, "total_turnover": 0.0}
    t = turnover.dropna().astype(dtype=float)
    if t.empty:
        return {"avg_turnover": 0.0, "total_turnover": 0.0}
    return {"avg_turnover": float(t.mean()), "total_turnover": float(t.sum())}


def cost_attribution(
    *,
    net_returns: pd.Series,
    gross_returns: pd.Series | None,
    costs: pd.Series | None
) -> dict[str, float]:
    """
    Compare gross and net compounded returns and report summed costs and cost drag. If
    gross returns are absent, reconstruct them by aligning net returns with costs,
    treating missing aligned values as zero.
    """
    net = net_returns.dropna().astype(dtype=float)
    c = costs.dropna().astype(dtype=float) if costs is not None else None
    if gross_returns is not None:
        gross = gross_returns.dropna().astype(dtype=float)
    elif c is not None:
        aligned_net, aligned_cost = net.align(
            c,
            join="outer",
            fill_value=0.0
        )
        gross = aligned_net + aligned_cost
    else:
        gross = net.copy()

    gross_pnl = (
        float(equity_curve_from_returns(returns=gross).iloc[-1] - 1.0)
        if not gross.empty
        else 0.0
    )
    net_pnl = (
        float(equity_curve_from_returns(returns=net).iloc[-1] - 1.0) if not net.empty else 0.0
    )
    total_cost = float(c.sum()) if c is not None and not c.empty else 0.0
    cost_drag = gross_pnl - net_pnl

    if abs(gross_pnl) > 1e-12:
        cost_to_gross_pnl = float(cost_drag / abs(gross_pnl))
    else:
        cost_to_gross_pnl = 0.0

    return {
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "total_cost": total_cost,
        "cost_drag": float(cost_drag),
        "cost_to_gross_pnl": cost_to_gross_pnl,
        "gross_return_sum": float(gross.sum()) if not gross.empty else 0.0,
        "net_return_sum": float(net.sum()) if not net.empty else 0.0,
        "cost_return_sum": total_cost,
    }


__all__ = [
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
