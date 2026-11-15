"""Compose trailing statistical and cycle diagnostics on synthetic OHLC observations."""

import numpy as np
import pandas as pd

from systematic_trading import features


def main() -> None:
    t = np.arange(
        256,
        dtype=float
    )
    index = pd.date_range(
        start="2025-01-01",
        periods=len(t),
        freq="15min",
        tz="UTC"
    )

    close = pd.Series(
        data=100 + 0.02 * t + np.sin(t / 4),
        index=index,
        name="close"
    )

    open_ = close.shift(periods=1)

    high = pd.concat(
        objs=[open_, close],
        axis=1
    ).max(axis=1) + 0.3

    low = pd.concat(
        objs=[open_, close],
        axis=1
    ).min(axis=1) - 0.3

    volatility = features.yang_zhang_volatility(
        open_=open_,
        high=high,
        low=low,
        close=close,
        window=20
    )

    X = pd.DataFrame(
        data={
            "hurst": features.hurst_exponent(
                prices=close,
                window=64
            ),
            "entropy": features.permutation_entropy(
                prices=close,
                window=32
            ),
            "path_efficiency": features.path_efficiency(
                prices=close,
                window=24
            ),
            "supersmoother": features.supersmoother(
                prices=close,
                period=10
            ),
            "mama": features.mama(prices=close),
            "volatility": volatility,
        },
        index=index
    )
    X = X.join(other=features.sinewave_indicator(prices=close))
    assert len(X) == len(close)
    assert X.volatility.iloc[:20].isna().all()
    assert X.iloc[-1].notna().all()
    print(X.notna().sum().to_string())
    print("Statistical and cycle diagnostics on synthetic observations; no fitting or predictive claims.")


if __name__ == "__main__":
    main()
