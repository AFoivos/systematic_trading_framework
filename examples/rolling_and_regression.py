"""Compose trailing statistics and separate future regression labels on synthetic bars."""

import numpy as np
import pandas as pd
from systematic_trading import features, targets
from systematic_trading.model_selection import (
    purged_walk_forward_split_indices,
    assert_no_forward_label_leakage,
)


def main() -> None:
    index = pd.date_range(
        start="2024-01-01",
        periods=180,
        freq="h",
        tz="UTC"
    )
    t = np.arange(
        len(index),
        dtype=float
    )
    prices = pd.Series(
        data=100 + 0.1 * t + np.sin(t),
        index=index,
        name="close"
    )
    benchmark = pd.Series(
        data=100 + 0.05 * t + np.cos(t / 3),
        index=index
    )
    returns, benchmark_returns = features.returns(prices=prices), features.returns(prices=benchmark)
    X = pd.DataFrame(
        data={
            "mean": features.rolling_mean(
                series=returns,
                window=12
            ),
            "rms": features.rms(
                series=returns,
                window=12
            ),
            "rank": features.rolling_percent_rank(
                series=returns,
                window=24
            ),
            "robust_zscore": features.robust_zscore(
                series=returns,
                window=24
            ),
        },
        index=index
    )
    parameters = features.rolling_beta_residual(
        asset_returns=returns,
        benchmark_returns=benchmark_returns,
        window=24
    )
    X = X.join(other=parameters)
    horizon = 6
    y = targets.residual_return(
        asset_forward_returns=targets.forward_return(
            prices=prices,
            horizon=horizon
        ),
        benchmark_forward_returns=targets.forward_return(
            prices=benchmark,
            horizon=horizon
        ),
        beta=parameters["beta"]
    )
    for fold in purged_walk_forward_split_indices(
        n_samples=len(index),
        train_size=90,
        test_size=30,
        purge_bars=horizon,
        max_folds=2
    ):
        assert_no_forward_label_leakage(
            train_idx=fold.train_idx,
            test_start=fold.test_start,
            target_horizon=horizon
        )
        usable = (
            X.iloc[fold.test_idx].notna().all(axis=1) & y.iloc[fold.test_idx].notna()
        )
        print(f"Test window {fold.test_start}:{fold.test_end}: {int(usable.sum())} usable rows")
    assert y.iloc[-horizon:].isna().all()
    print("Rolling and regression on synthetic observations; no model fitting or performance claim.")


if __name__ == "__main__":
    main()
