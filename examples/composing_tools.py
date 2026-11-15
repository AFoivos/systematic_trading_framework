"""Calculate shared intermediates once on explicitly synthetic observations."""

import numpy as np
import pandas as pd
from systematic_trading import features


def main() -> None:
    index = pd.date_range(
        start="2025-01-01",
        periods=192,
        freq="15min",
        tz="UTC"
    )
    prices = pd.Series(
        data=100 + np.arange(192) * 0.02 + np.sin(np.arange(192) / 4),
        index=index,
        name="close"
    )
    fast = features.ema(
        prices=prices,
        span=12
    )
    slow = features.ema(
        prices=prices,
        span=26
    )
    macd = features.macd_from_ema(
        fast_ema=fast,
        slow_ema=slow
    )
    ppo = features.ppo_from_ema(
        fast_ema=fast,
        slow_ema=slow
    )
    mesa = features.mesa_components(prices=prices)
    outputs = pd.DataFrame(
        data={
            "macd": macd.macd,
            "ppo": ppo.ppo,
            "mama": mesa.mama,
            "fama": mesa.fama,
            "phase_degrees": mesa.phase,
        },
        index=index
    )
    assert len(outputs) == len(prices)
    assert outputs.iloc[-1].notna().all()
    print(outputs.tail(n=3).to_string())
    print("Pure composition on synthetic observations; shared EMA and MESA intermediates.")


if __name__ == "__main__":
    main()
