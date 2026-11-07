from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiments.registry import FEATURE_REGISTRY, SIGNAL_REGISTRY
from src.signals.ema_stoch_rsi_pullback_signal import (
    build_ema_stoch_rsi_signal,
    ema_stoch_rsi_pullback_signal,
)


EXPECTED_COLUMNS = {
    "ema_stoch_ema_fast_above_slow",
    "ema_stoch_ema_fast_below_slow",
    "ema_stoch_bull_cross",
    "ema_stoch_bear_cross",
    "ema_stoch_bars_since_bull_cross",
    "ema_stoch_bars_since_bear_cross",
    "ema_stoch_ema_fast_slope",
    "ema_stoch_ema_slow_slope",
    "ema_stoch_ema_distance",
    "ema_stoch_ema_distance_pct",
    "ema_stoch_oversold_after_bull_cross",
    "ema_stoch_overbought_after_bear_cross",
    "ema_stoch_first_oversold_after_bull_cross",
    "ema_stoch_first_overbought_after_bear_cross",
    "ema_stoch_long_entry",
    "ema_stoch_short_entry",
    "signal_side",
    "signal_candidate",
}


def _frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01 00:00:00", periods=14, freq="30min", tz="UTC")
    return pd.DataFrame(
        {
            "open": [10.0, 9.5, 11.0, 12.0, 13.0, 14.0, 15.0, 14.0, 13.0, 11.0, 9.0, 8.0, 7.0, 6.0],
            "high": [10.2, 9.7, 11.2, 12.2, 13.2, 14.2, 15.2, 14.2, 13.2, 11.2, 9.2, 8.2, 7.2, 6.2],
            "low": [9.8, 9.3, 10.8, 11.8, 12.8, 13.8, 14.8, 13.8, 12.8, 10.8, 8.8, 7.8, 6.8, 5.8],
            "close": [10.0, 9.5, 11.0, 12.0, 13.0, 14.0, 15.0, 14.0, 13.0, 11.0, 9.0, 8.0, 7.0, 6.0],
            "ema_50": [np.nan, 9.0, 11.0, 12.0, 13.0, 14.0, 15.0, 14.0, 13.0, 11.0, 9.0, 8.0, 7.0, 6.0],
            "ema_150": [10.0] * 14,
            "stoch_rsi_k": [np.nan, 0.50, 0.40, 0.30, 0.15, 0.25, 0.40, 0.10, 0.30, 0.50, 0.85, 0.75, 0.86, 0.70],
            "stoch_rsi_d": [np.nan, 0.45, 0.35, 0.30, 0.16, 0.20, 0.35, 0.11, 0.25, 0.45, 0.80, 0.80, 0.82, 0.75],
            "stoch_rsi_recover_from_oversold": [0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
            "stoch_rsi_fall_from_overbought": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1],
        },
        index=idx,
    )


def _build(**params: object) -> pd.DataFrame:
    out, meta = build_ema_stoch_rsi_signal(_frame(), params)
    assert meta["kind"] == "ema_stoch_rsi_pullback"
    return out


def test_ema_stoch_signal_creates_expected_columns_and_is_registered() -> None:
    out = _build()

    assert EXPECTED_COLUMNS.issubset(out.columns)
    assert FEATURE_REGISTRY["ema_stoch_rsi_pullback"] is ema_stoch_rsi_pullback_signal
    assert SIGNAL_REGISTRY["ema_stoch_rsi_pullback"] is ema_stoch_rsi_pullback_signal


def test_ema_stoch_signal_detects_ema_crosses() -> None:
    out = _build()
    idx = out.index

    assert out.loc[idx[2], "ema_stoch_bull_cross"] == 1
    assert out["ema_stoch_bull_cross"].sum() == 1
    assert out.loc[idx[10], "ema_stoch_bear_cross"] == 1
    assert out["ema_stoch_bear_cross"].sum() == 1


def test_ema_stoch_signal_bars_since_crosses() -> None:
    out = _build()
    idx = out.index

    assert pd.isna(out.loc[idx[1], "ema_stoch_bars_since_bull_cross"])
    assert out.loc[idx[2], "ema_stoch_bars_since_bull_cross"] == pytest.approx(0.0)
    assert out.loc[idx[5], "ema_stoch_bars_since_bull_cross"] == pytest.approx(3.0)
    assert pd.isna(out.loc[idx[9], "ema_stoch_bars_since_bear_cross"])
    assert out.loc[idx[10], "ema_stoch_bars_since_bear_cross"] == pytest.approx(0.0)
    assert out.loc[idx[13], "ema_stoch_bars_since_bear_cross"] == pytest.approx(3.0)


def test_ema_stoch_signal_long_entry_requires_first_oversold_recovery_after_bull_cross() -> None:
    out = _build()
    idx = out.index

    assert out.loc[idx[4], "ema_stoch_oversold_after_bull_cross"] == 1
    assert out.loc[idx[4], "ema_stoch_first_oversold_after_bull_cross"] == 1
    assert out.loc[idx[4], "ema_stoch_long_entry"] == 0
    assert out.loc[idx[5], "ema_stoch_long_entry"] == 1
    assert out.loc[idx[5], "signal_side"] == 1
    assert out.loc[idx[5], "signal_candidate"] == 1


def test_ema_stoch_signal_short_entry_requires_first_overbought_fall_after_bear_cross() -> None:
    out = _build()
    idx = out.index

    assert out.loc[idx[10], "ema_stoch_overbought_after_bear_cross"] == 1
    assert out.loc[idx[10], "ema_stoch_first_overbought_after_bear_cross"] == 1
    assert out.loc[idx[10], "ema_stoch_short_entry"] == 0
    assert out.loc[idx[11], "ema_stoch_short_entry"] == 1
    assert out.loc[idx[11], "signal_side"] == -1
    assert out.loc[idx[11], "signal_candidate"] == 1


def test_ema_stoch_signal_first_pullback_only_blocks_multiple_entries_per_cross() -> None:
    first_only = _build(use_first_pullback_only=True)
    multiple = _build(use_first_pullback_only=False)

    assert first_only["ema_stoch_long_entry"].tolist().count(1) == 1
    assert first_only["ema_stoch_short_entry"].tolist().count(1) == 1
    assert multiple["ema_stoch_long_entry"].tolist().count(1) == 2
    assert multiple["ema_stoch_short_entry"].tolist().count(1) == 2


def test_ema_stoch_signal_output_domains_are_discrete() -> None:
    out = _build(use_first_pullback_only=False)

    assert set(out["signal_side"].unique()).issubset({-1, 0, 1})
    assert set(out["signal_candidate"].unique()).issubset({0, 1})


def test_ema_stoch_signal_is_causal_under_future_row_mutations() -> None:
    frame = _frame()
    baseline, _ = build_ema_stoch_rsi_signal(frame)

    mutated = frame.copy()
    future_idx = mutated.index[8:]
    mutated.loc[future_idx, ["close", "ema_50", "stoch_rsi_k", "stoch_rsi_d"]] = [
        [200.0, 200.0, 0.99, 0.01],
        [201.0, 201.0, 0.01, 0.99],
        [202.0, 202.0, 0.50, 0.50],
        [203.0, 203.0, 0.50, 0.50],
        [204.0, 204.0, 0.50, 0.50],
        [205.0, 205.0, 0.50, 0.50],
    ]
    changed, _ = build_ema_stoch_rsi_signal(mutated)

    cutoff = frame.index[7]
    pd.testing.assert_frame_equal(
        baseline.loc[:cutoff, sorted(EXPECTED_COLUMNS)],
        changed.loc[:cutoff, sorted(EXPECTED_COLUMNS)],
    )


def test_ema_stoch_signal_handles_initial_nans() -> None:
    out = _build()
    first = out.index[0]

    assert out.loc[first, "ema_stoch_bull_cross"] == 0
    assert out.loc[first, "ema_stoch_bear_cross"] == 0
    assert pd.isna(out.loc[first, "ema_stoch_bars_since_bull_cross"])
    assert out.loc[first, "signal_side"] == 0
    assert out.loc[first, "signal_candidate"] == 0


def test_ema_stoch_signal_missing_required_column_raises_clear_key_error() -> None:
    with pytest.raises(KeyError, match="ema_50"):
        build_ema_stoch_rsi_signal(_frame().drop(columns=["ema_50"]))
