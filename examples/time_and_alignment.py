"""Compose clocks and explicit release times using synthetic observations."""

import pandas as pd

from systematic_trading.data import (
    align_asof,
    convert_timezone,
    elapsed_time,
    hour_interval_mask,
)
from systematic_trading.features import cyclical_encoding


def main():
    events = pd.date_range(
        start="2025-01-06 10:00",
        periods=3,
        freq="h",
        tz="UTC"
    )
    observations = pd.DataFrame(
        data={"estimate": [1.0, 2.0, 3.0]},
        index=events
    )
    releases = events + pd.Timedelta(minutes=5)
    decisions = pd.date_range(
        start="2025-01-06 10:00",
        periods=7,
        freq="30min",
        tz="UTC"
    )
    aligned = align_asof(
        source=observations,
        target_index=decisions,
        available_at=releases,
        max_age="45min"
    )
    local_clock = convert_timezone(
        index=decisions,
        timezone="America/New_York"
    )
    local_window = hour_interval_mask(
        index=local_clock,
        start_hour=5,
        end_hour=8
    )
    clock_encoding = cyclical_encoding(
        values=pd.Series(
            data=local_clock.hour,
            index=decisions
        ),
        period=24.0
    )
    elapsed = elapsed_time(
        target_index=decisions,
        reference_index=decisions - pd.Timedelta(minutes=30),
        unit="minutes"
    )
    print("Time and availability on synthetic observations")
    print(
        aligned.values.join(other=aligned.available_at)
        .join(other=aligned.age)
        .join(other=aligned.within_tolerance)
    )
    print(
        pd.DataFrame(
            data={"local_window": local_window.to_numpy(), "elapsed_minutes": elapsed},
            index=decisions
        ).join(other=clock_encoding)
    )


if __name__ == "__main__":
    main()
