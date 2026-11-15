"""Reuse pointwise intermediates on deterministic, explicitly synthetic observations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from systematic_trading.features import (
    quote_midpoint,
    quote_metrics,
    candle_geometry,
    volume_from_pressure,
)


def main() -> None:
    index = pd.date_range(
        start="2025-01-01",
        periods=48,
        freq="h",
        tz="UTC"
    )
    position = np.arange(
        len(index),
        dtype=float
    )
    open_ = pd.Series(
        data=100.0 + 0.1 * position,
        index=index
    )
    close = open_ + 0.4 * np.sin(position / 3.0)
    high = pd.concat(
        objs=[open_, close],
        axis=1
    ).max(axis=1) + 0.5
    low = pd.concat(
        objs=[open_, close],
        axis=1
    ).min(axis=1) - 0.5
    volume = pd.Series(
        data=100.0 + position,
        index=index
    )
    bid, ask = close - 0.02, close + 0.02
    supplied_mid = quote_midpoint(
        bid=bid,
        ask=ask
    )
    quotes = quote_metrics(
        bid=bid,
        ask=ask,
        mid=supplied_mid
    )
    geometry = candle_geometry(
        open=open_,
        high=high,
        low=low,
        close=close
    )
    proxies = volume_from_pressure(
        volume=volume,
        pressure=geometry.pressure
    )
    result = pd.concat(
        objs=[quotes, geometry[["range", "body_ratio", "pressure"]], proxies],
        axis=1
    )
    print("Quotes and candles on synthetic observations")
    print(result.tail().to_string())


if __name__ == "__main__":
    main()
