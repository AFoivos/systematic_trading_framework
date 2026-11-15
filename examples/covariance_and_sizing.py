"""Compose supplied returns, portfolio volatility and exposure sizing."""

from __future__ import annotations

import pandas as pd

from systematic_trading.portfolio import (
    cap_weight_turnover,
    portfolio_pnl,
    portfolio_volatility,
    rolling_covariance,
    weight_exposures,
    weight_turnover,
)
from systematic_trading.risk import risk_budget_exposure, volatility_target_leverage


def main() -> None:
    returns = pd.DataFrame(
        data={
            "A": [0.010, -0.006, 0.008, -0.004, 0.002],
            "B": [-0.003, 0.005, 0.001, -0.002, 0.004],
        }
    )
    weights = pd.Series(data={"A": 0.6, "B": 0.4})
    covariances = rolling_covariance(
        returns=returns,
        window=3,
        lag=1
    )
    decision_position = max(covariances)
    covariance = covariances[decision_position]
    volatility = portfolio_volatility(
        weights=weights,
        covariance=covariance
    )
    leverage = volatility_target_leverage(
        volatility=volatility,
        target_volatility=0.004,
        max_leverage=1.5
    )
    stop_exposure = risk_budget_exposure(
        stop_distance=0.02,
        risk_budget=0.003
    )

    print("Covariance and sizing on synthetic returns")
    print(f"Decision {decision_position}, estimated volatility {volatility:.6f}")
    print(f"Volatility-target leverage {leverage:.4f}")
    print(f"Standalone stop-budget exposure {stop_exposure:.4f}")

    proposal = pd.Series(data={"A": -0.4, "B": 0.6})
    limited_weights = cap_weight_turnover(
        weights=proposal,
        previous_weights=weights,
        turnover_limit=0.3
    )
    turnover = weight_turnover(
        weights=limited_weights,
        previous_weights=weights
    )
    exposures = weight_exposures(weights=limited_weights)
    net = exposures["net_exposure"]
    gross = exposures["gross_exposure"]
    print(f"Turnover {turnover:.4f}, net {net:.4f}, gross {gross:.4f}")

    weight_path = pd.DataFrame(
        data=[weights, limited_weights],
        columns=returns.columns
    )
    accounting = portfolio_pnl(
        weights=weight_path,
        asset_returns=returns.iloc[: len(weight_path)],
        cost_per_turnover=0.001
    )
    print(f"Terminal equity {accounting.equity.iloc[-1]:.6f}")


if __name__ == "__main__":
    main()
