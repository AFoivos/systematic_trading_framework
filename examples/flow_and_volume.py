"""Compose flow tools from explicit synthetic volumes and synchronous quotes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from systematic_trading.features import (
    book_flow_components,
    rolling_flow_imbalance,
    trade_flow_components,
    vpin,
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
    buy = pd.Series(
        data=8.0 + position % 5,
        index=index
    )
    sell = pd.Series(
        data=4.0 + position % 3,
        index=index
    )
    components = trade_flow_components(
        buy_volume=buy,
        sell_volume=sell
    )
    result = pd.DataFrame(index=index)
    result["net_flow_4"] = rolling_flow_imbalance(
        signed_flow=components.signed_flow,
        window=4
    )
    result["bar_imbalance_8"] = vpin(
        signed_volume=components.signed_flow,
        total_volume=components.total_flow,
        window=8
    )
    result["bucket_vpin_3"] = vpin(
        signed_volume=components.signed_flow,
        total_volume=components.total_flow,
        window=3,
        bucket_volume=40.0
    )
    bid = pd.Series(
        data=100.0 + np.floor(position / 3.0),
        index=index
    )
    book = book_flow_components(
        bid_price=bid,
        ask_price=bid + 0.1,
        bid_size=buy,
        ask_size=sell
    )
    result["book_imbalance_4"] = rolling_flow_imbalance(
        signed_flow=book.signed_flow,
        total_flow=book.total_flow,
        window=4,
        normalize=True
    )
    print("Flow and volume on synthetic observations")
    print(result.tail().to_string())


if __name__ == "__main__":
    main()
