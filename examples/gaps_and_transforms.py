"""Inspect a synthetic gap and compose causal transforms without filling observations."""

import numpy as np
import pandas as pd
from systematic_trading import data, features


def main() -> None:
    index = pd.date_range(
        start="2025-01-01",
        periods=48,
        freq="15min",
        tz="UTC"
    )
    index = index[:24].append(index[24:] + pd.Timedelta(hours=2))
    prices = pd.Series(
        data=100 + np.arange(48) * 0.1 + np.sin(np.arange(48)),
        index=index,
        name="close"
    )
    gaps = data.gap_diagnostics(
        index=index,
        expected_bar_minutes=15
    )
    X = pd.DataFrame(
        data={
            "return_4": features.lagged_return(
                prices=prices,
                periods=4
            ),
            "efficiency": features.efficiency_ratio(
                prices=prices,
                window=4,
                contiguous_bars=gaps.contiguous_bars
            ),
            "difference": features.difference(
                series=prices,
                periods=2
            ),
            "rising": features.rising_flag(series=prices),
            "range": features.rolling_stat(
                series=prices,
                mode="maximum",
                window=4
            ),
            "gap": gaps.is_gap,
        },
        index=index
    )
    assert X.efficiency.iloc[24:28].isna().all()
    assert np.isfinite(X.efficiency.iloc[28])
    assert len(X) == len(prices)
    print(f"Observed gaps: {int(gaps.is_gap.sum())}; retained rows: {len(X)}")
    print("Gaps and transforms on synthetic observations; no data repair or model fitting.")


if __name__ == "__main__":
    main()
