"""Compose causal features and separate future labels on synthetic hourly bars."""

import numpy as np
import pandas as pd

from systematic_trading import features, targets
from systematic_trading.model_selection import (
    assert_no_forward_label_leakage,
    purged_walk_forward_split_indices,
)


def main() -> None:
    index = pd.date_range(
        start="2024-01-01",
        periods=180,
        freq="h",
        tz="UTC"
    )
    step = np.arange(
        len(index),
        dtype=float
    )
    close = pd.Series(
        data=100.0 + 0.03 * step + 2.0 * np.sin(step / 5.0),
        index=index,
        name="close"
    )
    high, low = close + 0.6, close - 0.6
    volume = pd.Series(
        data=1000.0 + 100.0 * np.cos(step / 7.0),
        index=index,
        name="volume"
    )
    returns = features.returns(prices=close)
    X = pd.DataFrame(
        data={
            "return": returns,
            "rsi": features.rsi(
                prices=close,
                window=14
            ),
            "vwap": features.vwap(
                price=close,
                volume=volume,
                window=20
            ),
            "volatility": features.rolling_volatility(
                returns=returns,
                window=20
            ),
        },
        index=index
    )
    X = X.join(
        other=features.adx(
            high=high,
            low=low,
            close=close,
            window=14
        )
    )
    horizon = 6
    y = targets.forward_return(
        prices=close,
        horizon=horizon
    )
    future_volatility = targets.future_realized_volatility(
        returns=returns,
        horizon=horizon
    )
    folds = purged_walk_forward_split_indices(
        n_samples=len(index),
        train_size=90,
        test_size=30,
        purge_bars=horizon,
        max_folds=2
    )
    for fold in folds:
        assert_no_forward_label_leakage(
            train_idx=fold.train_idx,
            test_start=fold.test_start,
            target_horizon=horizon
        )
        train_y = y.iloc[fold.train_idx].dropna()
        low_value, high_value = train_y.quantile(q=[0.25, 0.75])
        test_labels = targets.quantile_labels(
            values=y.iloc[fold.test_idx],
            low_value=float(low_value),
            high_value=float(high_value)
        )
        usable = X.iloc[fold.test_idx].notna().all(axis=1) & test_labels.notna()
        print(f"Test window {fold.test_start}:{fold.test_end}: {int(usable.sum())} usable labeled rows")
    assert X.index.equals(other=y.index)
    assert y.iloc[-horizon:].isna().all()
    assert future_volatility.iloc[-horizon:].isna().all()
    print("Features and targets on synthetic observations; no model fitting or performance claim.")


if __name__ == "__main__":
    main()
