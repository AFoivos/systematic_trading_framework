"""Use supplied synthetic measurements and explicit state-space variances."""

import numpy as np
import pandas as pd

from systematic_trading.features import kalman_local_linear, kalman_mean_reverting


def main():
    index = pd.date_range(
        start="2025-01-01",
        periods=120,
        freq="h",
        tz="UTC"
    )
    position = np.arange(
        len(index),
        dtype=float
    )
    measurements = pd.Series(
        data=10.0 + position * 0.02 + 0.1 * np.sin(position / 4.0),
        index=index
    )
    measurements.iloc[40:43] = np.nan
    local = kalman_local_linear(
        values=measurements,
        level_process_variance=0.001,
        drift_process_variance=0.0001,
        observation_variance=0.01
    )
    reverting = kalman_mean_reverting(
        values=measurements,
        baseline=10.0,
        persistence=0.98,
        process_variance=0.001,
        observation_variance=0.01
    )
    assert local.index.equals(other=index) and reverting.index.equals(other=index)
    assert local.loc[index[40:43], "innovation"].isna().all()
    assert local.loc[index[40:43], "level"].notna().all()
    print("State-space filters on synthetic observations")
    print(local[["level", "drift", "level_variance", "innovation_z"]].tail())
    print(reverting[["state", "state_variance", "innovation_z"]].tail())
    print("Outputs at t include measurements[t]; no future smoothing or performance claim.")


if __name__ == "__main__":
    main()
