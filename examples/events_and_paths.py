"""Compose generic events and paths on synthetic observations without policy presets."""

import numpy as np
import pandas as pd
from systematic_trading import features, evaluation


def main() -> None:
    index = pd.date_range(
        start="2025-01-01",
        periods=96,
        freq="15min",
        tz="UTC"
    )
    values = pd.Series(
        data=100 + np.arange(96) * 0.02 + np.sin(np.arange(96) / 3),
        index=index,
        name="price"
    )
    pivots = features.confirmed_extrema(
        high=values + 0.5,
        low=values - 0.5,
        left_bars=2,
        right_bars=3
    )
    ages = features.bars_since_event(events=pivots.high_event)
    paths = pd.DataFrame(
        data={
            "drawdown": evaluation.drawdown_path(values=values),
            "rolling_drawdown": features.rolling_max_drawdown(
                values=values,
                window=16
            ),
            "rolling_drawup": features.rolling_max_drawup(
                values=values,
                window=16
            ),
            "sample_entropy": features.sample_entropy(
                values=values,
                window=8
            ),
            "high_age": ages,
        },
        index=index
    )
    assert paths.index.equals(other=index)
    assert pivots.high_event.iloc[:5].eq(other=0).all()
    assert paths.rolling_drawdown.iloc[:15].isna().all()
    print(paths.tail(n=3).to_string())
    print("Events and paths on synthetic observations; no regime or trading rules.")


if __name__ == "__main__":
    main()
