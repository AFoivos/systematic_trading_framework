"""Optional Hilbert endpoint calculations on clearly synthetic observations."""

import numpy as np
import pandas as pd
from systematic_trading.features.scipy_signal import hilbert_endpoint


def main() -> None:
    index = pd.date_range(
        start="2025-01-01",
        periods=96,
        freq="15min",
        tz="UTC"
    )
    values = pd.Series(
        data=100 + np.sin(np.arange(96) * 2 * np.pi / 16),
        index=index,
        name="price"
    )
    result = hilbert_endpoint(
        values=values,
        window=32
    )
    assert result.iloc[:31].isna().all().all()
    assert result.iloc[31:].notna().all().all()
    print(result.tail(n=3).to_string())
    print("Hilbert endpoint on synthetic observations; phase in radians, frequency in cycles/observation.")


if __name__ == "__main__":
    main()
