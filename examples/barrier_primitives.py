"""Evaluate explicitly bounded synthetic paths without generating a strategy."""

import pandas as pd

from systematic_trading.targets import first_barrier_touch, resolve_barrier_tie


def main():
    index = pd.date_range(
        start="2025-01-01",
        periods=4,
        freq="h",
        tz="UTC"
    )
    high = pd.Series(
        data=[100.0, 100.5, 102.5, 104.0],
        index=index
    )
    low = pd.Series(
        data=[100.0, 99.5, 99.0, 97.0],
        index=index
    )
    outcome = first_barrier_touch(
        high=high,
        low=low,
        upper=102.0,
        lower=98.0,
        start=1,
        stop=4,
        tie_break="ambiguous"
    )
    assert outcome.kind == "upper" and outcome.position == 2
    ambiguous = first_barrier_touch(
        high=high,
        low=low,
        upper=102.0,
        lower=98.0,
        start=3,
        stop=4,
        tie_break="ambiguous"
    )
    assert ambiguous.kind == "ambiguous"
    print("Barrier primitives on synthetic supplied paths")
    print(outcome)
    print(
        "First touch timestamp:",
        index[outcome.position]
    )
    print(ambiguous)
    print(
        "Explicit equal-distance handling:",
        resolve_barrier_tie(
            upper=102.0,
            lower=98.0,
            open=100.0,
            tie_break="closest_to_open"
        )
    )
    print("These are supplied future-path outcomes; keep them outside causal model inputs.")


if __name__ == "__main__":
    main()
