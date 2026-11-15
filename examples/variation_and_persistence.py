"""Compose trailing diagnostics on deterministic synthetic observations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from systematic_trading.features import (
    realized_semivariance,
    realized_variation_components,
    variance_ratio_components,
    rolling_mean_reversion,
    rolling_trend_correlation,
)


def main() -> None:
    index = pd.date_range(
        start="2025-01-01",
        periods=96,
        freq="h",
        tz="UTC"
    )
    positions = np.arange(
        len(index),
        dtype=float
    )
    log_prices = pd.Series(
        data=4.0 + 0.001 * positions + 0.02 * np.sin(positions / 4.0),
        index=index
    )
    returns = log_prices.diff()
    squared, absolute = returns.pow(other=2), returns.abs()
    components = realized_variation_components(
        returns=returns,
        window=16,
        squared_returns=squared,
        absolute_returns=absolute
    )
    semivariance = realized_semivariance(
        returns=returns,
        window=16,
        squared_returns=squared
    )
    ratio = variance_ratio_components(
        one_period_returns=returns,
        horizon_returns=log_prices.diff(periods=4),
        window=16,
        horizon=4
    )
    reversion = rolling_mean_reversion(
        values=pd.Series(
            data=np.sin(positions / 4.0),
            index=index
        ),
        window=16
    )
    result = components.copy()
    result["semivariance_imbalance"] = semivariance.imbalance
    result["variance_ratio"] = ratio.variance_ratio
    result["ar1_half_life"] = reversion.half_life
    result["trend_correlation"] = rolling_trend_correlation(
        values=log_prices,
        window=16
    )
    print("Variation and persistence on synthetic observations")
    print(result.tail().to_string())


if __name__ == "__main__":
    main()
