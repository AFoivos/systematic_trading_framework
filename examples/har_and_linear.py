"""Fit caller-defined future levels with explicit training-label boundaries."""

import numpy as np
import pandas as pd

from systematic_trading.features import har_design
from systematic_trading.models import fit_ridge, predict_linear


def main():
    index = pd.date_range(
        start="2025-01-01",
        periods=480,
        freq="h",
        tz="UTC"
    )
    values = pd.Series(
        data=-8.0 + 0.1 * np.sin(np.arange(480) / 13.0) + np.arange(480) * 0.0001,
        index=index,
        name="synthetic_log_variance"
    )
    design = har_design(values=values)
    horizon, train_stop = 5, 360
    target = values.shift(periods=-horizon)
    label_time = pd.Series(
        data=index,
        index=index
    ).shift(periods=-horizon)
    training = (pd.Series(
        data=np.arange(len(index)),
        index=index
    ) < train_stop) & (
        label_time <= index[train_stop - 1]
    )
    fitted = fit_ridge(
        X_train=design.loc[training],
        y_train=target.loc[training],
        missing="drop"
    )
    predictions = predict_linear(
        X=design.iloc[train_stop:],
        fitted=fitted
    )
    assert label_time.loc[training].max() <= index[train_stop - 1]
    assert fitted.training_rows == 116
    assert len(predictions) == len(index) - train_stop
    print("HAR and linear fitting on synthetic observations")
    print(f"Training cutoff: {index[train_stop-1]}; fitted rows: {fitted.training_rows}")
    print(predictions.head())
    print("Predictions remain supplied-target log-variance units; no automatic volatility conversion.")


if __name__ == "__main__":
    main()
