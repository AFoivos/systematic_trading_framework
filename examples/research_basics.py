"""Indicators, purged folds, and descriptive metrics on synthetic observations."""

import numpy as np
import pandas as pd

from systematic_trading.evaluation import (
    max_drawdown,
    equity_curve_from_returns,
    sharpe_ratio,
)
from systematic_trading.features import atr, ema, rsi, sma
from systematic_trading.model_selection import (
    assert_no_forward_label_leakage,
    purged_walk_forward_split_indices,
)


def main() -> None:
    rng = np.random.default_rng(seed=7)
    index = pd.date_range(
        start="2024-01-01",
        periods=180,
        freq="h",
        tz="UTC"
    )
    close = pd.Series(
        data=100.0 * np.exp(
            np.cumsum(
                a=rng.normal(
                    loc=0.0,
                    scale=0.002,
                    size=len(index)
                )
            )
        ),
        index=index,
        name="close"
    )
    open_price = close.shift(periods=1).fillna(value=close.iloc[0])
    high = pd.concat(
        objs=[open_price, close],
        axis=1
    ).max(axis=1) * 1.001
    low = pd.concat(
        objs=[open_price, close],
        axis=1
    ).min(axis=1) * 0.999
    features = pd.DataFrame(
        data={
            "atr_14": atr(
                high=high,
                low=low,
                close=close,
                window=14
            ),
            "ema_20": ema(
                prices=close,
                span=20
            ),
            "sma_20": sma(
                prices=close,
                window=20
            ),
            "rsi_14": rsi(
                prices=close,
                window=14
            ),
        }
    )
    folds = purged_walk_forward_split_indices(
        n_samples=len(close),
        train_size=80,
        test_size=20,
        purge_bars=12,
        embargo_bars=2
    )
    for fold in folds:
        assert_no_forward_label_leakage(
            train_idx=fold.train_idx,
            test_start=fold.test_start,
            target_horizon=12
        )
    returns = close.pct_change(fill_method=None)
    print("Synthetic observations; no model fitting, trading strategy, or predictive claim.")
    print(features.tail().to_string())
    print(f"Chronological folds for a 12-bar forward label: {len(folds)}")
    print(
        {
            "synthetic_asset_sharpe": sharpe_ratio(
                returns=returns,
                periods_per_year=365 * 24
            ),
            "synthetic_asset_max_drawdown": max_drawdown(equity=equity_curve_from_returns(returns=returns)),
        }
    )


if __name__ == "__main__":
    main()
