"""Build future labels on a synthetic price grid with explicit entry timing."""

import pandas as pd

from systematic_trading.targets import triple_barrier_outcomes


def main():
    index = pd.date_range(
        start="2025-01-01",
        periods=5,
        freq="h",
        tz="UTC"
    )
    prices = pd.DataFrame(
        data={
            "open": [100.0, 100.0, 101.0, 103.0, 102.0],
            "high": [100.0, 101.5, 103.0, 104.0, 103.0],
            "low": [100.0, 99.5, 100.0, 102.0, 101.0],
            "close": [100.0, 101.0, 103.0, 103.0, 102.0],
        },
        index=index
    )
    labels = triple_barrier_outcomes(
        high=prices.high,
        low=prices.low,
        close=prices.close,
        open=prices.open,
        entry_at="open",
        entry_delay=1,
        horizon=2,
        upper_distance=2.0,
        lower_distance=1.0,
        tie_break="ambiguous",
        open_priority=True
    )
    first = labels.iloc[0]
    assert first.label == 1.0 and first.gross_r == 2.0 and first.label_position == 2
    print("Triple-barrier labels on synthetic supplied paths")
    print(
        labels[
            [
                "kind",
                "entry_position",
                "label_position",
                "label",
                "gross_r",
                "mfe_r",
                "mae_r",
            ]
        ]
    )
    print(
        "First label is available by the close of:",
        index[first.label_position]
    )
    print("Use the outcome as y, and purge training labels that overlap validation.")


if __name__ == "__main__":
    main()
