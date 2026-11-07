from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiments.orchestration.feature_stage import apply_feature_steps
from src.experiments.registry import FEATURE_REGISTRY
from src.features.extrema_context import swing_extrema_context
from src.features.technical.extrema import (
    confirm_extrema_without_lookahead,
    detect_local_extrema,
)


def _swing_frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=12, freq="h", tz="UTC")
    close = pd.Series([1.0, 2.0, 3.0, 6.0, 4.0, 3.0, 4.0, 5.0, 4.0, 2.0, 3.0, 4.0], index=idx)
    return pd.DataFrame(
        {
            "open": close.shift(1).fillna(close.iloc[0] - 0.1),
            "high": close + 0.2,
            "low": close - 0.2,
            "close": close,
            "volume": np.arange(100.0, 112.0),
            "atr_proxy": 1.0,
        },
        index=idx,
    )


def test_detect_local_extrema_finds_expected_raw_highs_and_lows() -> None:
    df = _swing_frame()

    out = detect_local_extrema(
        df,
        high_col="high",
        low_col="low",
        close_col="close",
        left_bars=1,
        right_bars=1,
        use_col_for_high="close",
        use_col_for_low="close",
        strict=True,
    )

    high_times = out.index[out["raw_local_high"] == 1].tolist()
    low_times = out.index[out["raw_local_low"] == 1].tolist()

    assert high_times == [
        pd.Timestamp("2024-01-01 03:00:00", tz="UTC"),
        pd.Timestamp("2024-01-01 07:00:00", tz="UTC"),
    ]
    assert low_times == [
        pd.Timestamp("2024-01-01 05:00:00", tz="UTC"),
        pd.Timestamp("2024-01-01 09:00:00", tz="UTC"),
    ]
    assert out.loc[pd.Timestamp("2024-01-01 03:00:00", tz="UTC"), "raw_local_high_price"] == pytest.approx(6.0)


def test_confirmed_extrema_appear_only_after_right_bar_delay() -> None:
    df = _swing_frame()
    raw = detect_local_extrema(
        df,
        left_bars=1,
        right_bars=3,
        use_col_for_high="close",
        use_col_for_low="close",
    )

    confirmed = confirm_extrema_without_lookahead(raw, right_bars=3)

    pivot_ts = pd.Timestamp("2024-01-01 03:00:00", tz="UTC")
    confirm_ts = pd.Timestamp("2024-01-01 06:00:00", tz="UTC")
    assert confirmed.loc[pivot_ts, "confirmed_local_high"] == 0
    assert confirmed.loc[confirm_ts, "confirmed_local_high"] == 1
    assert confirmed.loc[confirm_ts, "confirmed_local_high_price"] == pytest.approx(6.0)


def test_swing_context_does_not_update_last_extrema_before_confirmation() -> None:
    df = _swing_frame()

    out = swing_extrema_context(
        df,
        high_col="high",
        low_col="low",
        close_col="close",
        normalizer_col="atr_proxy",
        normalizer_mode="price",
        left_bars=1,
        right_bars=3,
        prefix="swing",
    )

    assert pd.isna(out.loc[pd.Timestamp("2024-01-01 03:00:00", tz="UTC"), "swing_last_high"])
    assert pd.isna(out.loc[pd.Timestamp("2024-01-01 05:00:00", tz="UTC"), "swing_last_high"])
    assert out.loc[pd.Timestamp("2024-01-01 03:00:00", tz="UTC"), "swing_confirmed_local_high"] == 0
    assert out.loc[pd.Timestamp("2024-01-01 06:00:00", tz="UTC"), "swing_confirmed_local_high"] == 1
    assert out.loc[pd.Timestamp("2024-01-01 06:00:00", tz="UTC"), "swing_last_high"] == pytest.approx(6.2)
    assert out.loc[pd.Timestamp("2024-01-01 06:00:00", tz="UTC"), "swing_last_high_age"] == pytest.approx(0.0)
    assert not any("raw_local_" in column for column in out.columns)
    assert not any("pre_local_" in column for column in out.columns)


def test_swing_context_normalized_distances_do_not_emit_inf() -> None:
    df = _swing_frame()
    df["atr_proxy"] = [1.0, 1.0, 0.0, np.nan, 1.0, 1.0, 1.0, 0.0, 1.0, np.nan, 1.0, 1.0]

    out = swing_extrema_context(
        df,
        normalizer_col="atr_proxy",
        normalizer_mode="price",
        left_bars=1,
        right_bars=1,
    )

    normalized_cols = [
        "swing_dist_to_last_high_atr",
        "swing_dist_from_last_low_atr",
        "swing_range_atr",
        "swing_position_in_range",
    ]
    assert not np.isinf(out[normalized_cols].to_numpy(dtype=float)).any()


def test_live_builder_blocks_research_labels() -> None:
    df = _swing_frame()

    with pytest.raises(ValueError, match="future/research-only.*model features"):
        swing_extrema_context(
            df,
            normalizer_col="atr_proxy",
            left_bars=1,
            right_bars=1,
            include_research_labels=True,
            research_label_lead_bars=2,
        )


def test_swing_extrema_context_is_registered_feature_step() -> None:
    assert FEATURE_REGISTRY["swing_extrema_context"] is swing_extrema_context


def test_apply_feature_steps_smoke_adds_swing_columns() -> None:
    df = _swing_frame()

    out = apply_feature_steps(
        df,
        [
            {
                "step": "swing_extrema_context",
                "params": {
                    "high_col": "high",
                    "low_col": "low",
                    "close_col": "close",
                    "normalizer_col": "atr_proxy",
                    "normalizer_mode": "price",
                    "left_bars": 1,
                    "right_bars": 1,
                    "prefix": "swing",
                },
            }
        ],
    )

    expected = {
        "swing_confirmed_local_high",
        "swing_confirmed_local_low",
        "swing_last_high",
        "swing_last_low",
        "swing_dist_to_last_high_atr",
        "swing_structure_score",
    }
    assert expected.issubset(set(out.columns))
    assert not any("raw_local_" in column for column in out.columns)
    assert not any("pre_local_" in column for column in out.columns)


def test_swing_context_is_prefix_invariant_through_last_confirmed_bar() -> None:
    df = _swing_frame()
    cutoff = 9
    prefix = swing_extrema_context(
        df.iloc[:cutoff],
        normalizer_col="atr_proxy",
        left_bars=1,
        right_bars=3,
    )
    extended = swing_extrema_context(
        df,
        normalizer_col="atr_proxy",
        left_bars=1,
        right_bars=3,
    ).iloc[:cutoff]

    pd.testing.assert_frame_equal(
        prefix.filter(regex="^swing_"),
        extended.filter(regex="^swing_"),
        check_exact=False,
        rtol=1e-7,
        atol=1e-7,
    )
