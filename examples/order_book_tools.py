"""Compose depth and microprice from synthetic, caller-supplied observations."""

import pandas as pd

from systematic_trading.features import book_depth, microprice


def main():
    index = pd.date_range(
        start="2025-01-06 10:00",
        periods=3,
        freq="min",
        tz="UTC"
    )
    bid_sizes = pd.DataFrame(
        data=[[2.0, 1.0], [3.0, 4.0], [1.0, 2.0]],
        index=index
    )
    ask_sizes = pd.DataFrame(
        data=[[3.0, 4.0], [1.0, 2.0], [5.0, 1.0]],
        index=index
    )
    best_bid = pd.Series(
        data=[100.0, 100.5, 100.25],
        index=index
    )
    best_ask = pd.Series(
        data=[101.0, 101.5, 101.25],
        index=index
    )
    top = book_depth(
        bid_sizes=bid_sizes,
        ask_sizes=ask_sizes,
        levels=1
    )
    weighted_price = microprice(
        bid=best_bid,
        ask=best_ask,
        bid_size=top.bid_depth,
        ask_size=top.ask_depth,
        total_size=top.total_depth
    )
    print("Depth and microprice on synthetic observations")
    print(top.join(other=weighted_price))
    print("Two-level depth supplied by the researcher")
    print(
        book_depth(
            bid_sizes=bid_sizes,
            ask_sizes=ask_sizes
        )
    )


if __name__ == "__main__":
    main()
