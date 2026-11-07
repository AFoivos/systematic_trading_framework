from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.targets.candidate_expected_r import build_candidate_expected_r_target
from src.targets.registry import TARGET_REGISTRY


def _base_frame(rows: int = 5) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01 09:00", periods=rows, freq="30min")
    return pd.DataFrame(
        {
            "signal_candidate": [1.0] + [0.0] * (rows - 1),
            "signal_side": [1.0] + [0.0] * (rows - 1),
            "open": [50.0] + [100.0] * (rows - 1),
            "high": [50.0] + [101.0] * (rows - 1),
            "low": [50.0] + [99.5] * (rows - 1),
            "close": [50.0] + [100.0] * (rows - 1),
            "atr_over_price_14": [0.01] * rows,
        },
        index=idx,
    )


def _cfg(**overrides: object) -> dict[str, object]:
    cfg: dict[str, object] = {
        "kind": "candidate_expected_r",
        "entry_price_mode": "next_open",
        "target_r_min": 0.75,
        "take_profit_r": 2.5,
        "stop_loss_r": 1.5,
        "max_holding_bars": 2,
        "stop_mode": "volatility_stop",
        "tie_break": "conservative",
        "allow_partial_horizon": False,
    }
    cfg.update(overrides)
    return cfg


def test_registered_and_labels_only_candidate_rows() -> None:
    df = _base_frame()
    df.loc[df.index[1], "high"] = 103.0

    out, label_col, fwd_col, meta = build_candidate_expected_r_target(df, _cfg())

    assert "candidate_expected_r" in TARGET_REGISTRY
    assert label_col == "label"
    assert fwd_col == "target_event_ret"
    assert out.loc[df.index[0], "label"] == pytest.approx(1.0)
    assert np.isnan(out.loc[df.index[1], "label"])
    assert out.loc[df.index[1], "target_candidate"] == pytest.approx(0.0)
    assert meta["candidate_rows"] == 1
    assert meta["labeled_rows"] == 1


def test_next_open_entry_mode_uses_following_open() -> None:
    df = _base_frame()
    df.loc[df.index[0], "close"] = 75.0
    df.loc[df.index[1], "open"] = 101.0
    df.loc[df.index[1], "high"] = 104.0

    out, _, _, _ = build_candidate_expected_r_target(df, _cfg())

    assert out.loc[df.index[0], "target_entry_price"] == pytest.approx(101.0)


def test_current_close_entry_mode_uses_current_close() -> None:
    df = _base_frame()
    df.loc[df.index[0], "close"] = 100.5
    df.loc[df.index[0], "high"] = 103.5

    out, _, _, _ = build_candidate_expected_r_target(df, _cfg(entry_price_mode="current_close"))

    assert out.loc[df.index[0], "target_entry_price"] == pytest.approx(100.5)


def test_take_profit_first() -> None:
    df = _base_frame()
    df.loc[df.index[1], "high"] = 103.0

    out, _, _, meta = build_candidate_expected_r_target(df, _cfg())

    assert out.loc[df.index[0], "target_exit_reason"] == "take_profit"
    assert out.loc[df.index[0], "target_trade_r"] == pytest.approx(2.5 / 1.5)
    assert meta["exit_reason_counts"]["take_profit"] == 1


def test_stop_loss_first() -> None:
    df = _base_frame()
    df.loc[df.index[1], "low"] = 98.0

    out, _, _, meta = build_candidate_expected_r_target(df, _cfg())

    assert out.loc[df.index[0], "target_exit_reason"] == "stop_loss"
    assert out.loc[df.index[0], "target_trade_r"] == pytest.approx(-1.0)
    assert out.loc[df.index[0], "label"] == pytest.approx(0.0)
    assert meta["exit_reason_counts"]["stop_loss"] == 1


def test_max_holding_close() -> None:
    df = _base_frame()
    df.loc[df.index[2], "close"] = 100.6

    out, _, _, _ = build_candidate_expected_r_target(df, _cfg(target_r_min=0.3))

    assert out.loc[df.index[0], "target_exit_reason"] == "max_holding_close"
    assert out.loc[df.index[0], "target_trade_r"] == pytest.approx(0.4)
    assert out.loc[df.index[0], "label"] == pytest.approx(1.0)


def test_unavailable_tail_is_unlabeled() -> None:
    df = _base_frame(rows=4)
    df["signal_candidate"] = [0.0, 0.0, 1.0, 0.0]
    df["signal_side"] = [0.0, 0.0, 1.0, 0.0]

    out, _, _, meta = build_candidate_expected_r_target(df, _cfg(max_holding_bars=2))

    assert np.isnan(out.loc[df.index[2], "label"])
    assert out.loc[df.index[2], "target_exit_reason"] == "unavailable_tail"
    assert meta["exit_reason_counts"]["unavailable_tail"] == 1


def test_invalid_volatility_leaves_candidate_unlabeled() -> None:
    df = _base_frame()
    df.loc[df.index[0], "atr_over_price_14"] = 0.0

    out, _, _, _ = build_candidate_expected_r_target(df, _cfg())

    assert np.isnan(out.loc[df.index[0], "label"])
    assert out.loc[df.index[0], "target_exit_reason"] == "invalid_entry"


def test_tie_break_conservative_resolves_double_touch_to_stop() -> None:
    df = _base_frame()
    df.loc[df.index[1], ["high", "low"]] = [103.0, 98.0]

    out, _, _, _ = build_candidate_expected_r_target(df, _cfg(tie_break="conservative"))

    assert out.loc[df.index[0], "target_exit_reason"] == "stop_loss"
    assert out.loc[df.index[0], "target_trade_r"] == pytest.approx(-1.0)


def test_clipped_r_and_mfe_mae_calculations() -> None:
    df = _base_frame()
    df.loc[df.index[1], ["high", "low"]] = [103.0, 99.0]

    out, _, _, meta = build_candidate_expected_r_target(df, _cfg(clip_r=[-0.5, 1.0]))

    assert out.loc[df.index[0], "target_trade_r_clipped"] == pytest.approx(1.0)
    assert out.loc[df.index[0], "target_mfe_r"] == pytest.approx(2.0)
    assert out.loc[df.index[0], "target_mae_r"] == pytest.approx(-2.0 / 3.0)
    assert out.loc[df.index[0], "target_time_to_mfe"] == pytest.approx(0.0)
    assert out.loc[df.index[0], "target_time_to_mae"] == pytest.approx(0.0)
    assert meta["avg_mfe_r"] == pytest.approx(2.0)
    assert "target_trade_r_clipped" in meta["output_cols"]


def test_no_feature_leakage_columns_are_prefixed_as_target_outputs() -> None:
    out, _, _, meta = build_candidate_expected_r_target(_base_frame(), _cfg(allow_partial_horizon=True))

    leaked_like_features = [col for col in meta["output_cols"] if not (col == "label" or col.startswith("target_"))]
    assert leaked_like_features == []
    assert "target_event_ret" in out.columns
