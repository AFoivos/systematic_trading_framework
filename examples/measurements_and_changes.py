"""Compose supplied-observation measurements without a strategy or data workflow."""

import numpy as np
import pandas as pd

from systematic_trading.features import (
    ohlc_variance_components,
    ewm_mean,
    standardized_change,
    scaled_change,
    efficiency_ratio,
)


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
    close = pd.Series(
        data=100.0 + 0.05 * position + 0.2 * np.sin(position / 5.0),
        index=index
    )
    open_ = close.shift(periods=1).fillna(value=close.iloc[0])
    high, low = (
        pd.concat(
            objs=[open_, close],
            axis=1
        ).max(axis=1) + 0.5,
        pd.concat(
            objs=[open_, close],
            axis=1
        ).min(axis=1) - 0.5,
    )
    components = ohlc_variance_components(
        open_=open_,
        high=high,
        low=low,
        close=close
    )
    reset = pd.Series(
        data=False,
        index=index
    )
    reset.iloc[60] = True
    smoothed = ewm_mean(
        values=components.drop(columns="log_range"),
        span=5,
        min_periods=2,
        reset=reset
    )
    supplied_errors = pd.Series(
        data=0.25,
        index=index
    )
    change = standardized_change(
        values=close,
        standard_errors=supplied_errors,
        periods=5
    )
    scaled = scaled_change(
        values=close,
        scale=pd.Series(
            data=2.0,
            index=index
        ),
        periods=5,
        change=change.change
    )
    absolute_changes = close.diff().abs()
    efficiency = efficiency_ratio(
        prices=close,
        window=5,
        denominator_policy="add",
        absolute_changes=absolute_changes
    )
    assert components.index.equals(other=index) and scaled.index.equals(other=index)
    assert scaled.iloc[:5].isna().all()
    print("Measurements and changes on synthetic observations")
    print(smoothed.tail(n=3))
    print(change.tail(n=3))
    print(pd.DataFrame(data={"scaled_change": scaled, "efficiency": efficiency}).tail(n=3))
    print("Noise, scales and reset flags are supplied explicitly; outputs at t include the completed bar at t.")


if __name__ == "__main__":
    main()
