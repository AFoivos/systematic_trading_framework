from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.experiments.optuna_search import load_search_space_yaml, normalize_search_space, prepare_trial_config
from src.experiments.orchestration.feature_stage import apply_feature_steps
from src.experiments.registry import FEATURE_REGISTRY, SIGNAL_REGISTRY
from src.features.technical.indicator_pullback import add_indicator_pullback_features
from src.signals.indicator_model_adaptive_pullback import (
    build_indicator_model_adaptive_pullback_signal,
    indicator_model_adaptive_pullback_signal,
)
from src.signals.meta_probability_side_signal import meta_probability_side_signal
from src.targets import build_directional_triple_barrier_target
from src.utils.config import load_experiment_config


def _derived_frame(periods: int = 130) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=periods, freq="30min", tz="UTC")
    close = pd.Series(np.linspace(100.0, 112.0, periods), index=idx)
    out = pd.DataFrame(index=idx)
    out["open"] = close.shift(1).fillna(close.iloc[0] - 0.05)
    out["high"] = pd.concat([out["open"], close], axis=1).max(axis=1) + 0.30
    out["low"] = pd.concat([out["open"], close], axis=1).min(axis=1) - 0.30
    out["close"] = close
    out["ema_20"] = close.ewm(span=20, adjust=False).mean()
    out["ema_50"] = close.ewm(span=50, adjust=False).mean()
    out["ema_100"] = close.ewm(span=100, adjust=False).mean()
    out["atr_14"] = 0.75
    out["macd_hist"] = np.linspace(-0.1, 0.2, periods)
    out["rsi_14"] = np.linspace(45.0, 62.0, periods)
    out["stoch_rsi_k"] = np.linspace(0.25, 0.75, periods)
    out["stoch_rsi_d"] = out["stoch_rsi_k"].rolling(3, min_periods=1).mean()
    out["bollinger_bandwidth"] = np.linspace(0.02, 0.05, periods)
    out["bollinger_percent_b"] = np.linspace(0.35, 0.65, periods)
    return out


def _signal_frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=4, freq="30min", tz="UTC")
    return pd.DataFrame(
        {
            "close": [100.0, 99.8, 100.0, 100.2],
            "ema_20": [99.0, 100.0, 101.0, 100.0],
            "ema_50": [98.0, 99.0, 102.0, 101.0],
            "ema_100": [97.0, 98.0, 103.0, 102.0],
            "ema_slope_20": [0.2, 0.3, -0.3, -0.2],
            "ema_slope_50": [0.1, 0.2, -0.2, -0.1],
            "adx_14": [25.0, 25.0, 25.0, 25.0],
            "macd_hist": [0.00, 0.05, 0.05, -0.05],
            "macd_hist_slope": [0.0, 0.05, 0.0, -0.10],
            "rsi_14": [55.0, 56.0, 45.0, 44.0],
            "stoch_rsi_k": [0.40, 0.55, 0.60, 0.45],
            "stoch_rsi_d": [0.45, 0.50, 0.55, 0.50],
            "stoch_rsi_cross_up": [0, 1, 0, 0],
            "stoch_rsi_cross_down": [0, 0, 0, 1],
            "atr_pct_rank_100": [0.5, 0.5, 0.5, 0.5],
            "bollinger_bandwidth": [0.03, 0.03, 0.03, 0.03],
            "bollinger_bandwidth_rank_100": [0.5, 0.5, 0.5, 0.5],
            "distance_from_ema20_atr": [0.2, 0.2, 0.2, 0.2],
        },
        index=idx,
    )


def test_indicator_pullback_features_are_registered_and_emit_expected_columns() -> None:
    out = add_indicator_pullback_features(
        _derived_frame(),
        asset="US100",
        asset_vocab=["XAUUSD", "US100", "US30", "SPX500", "GER40"],
    )

    expected = {
        "ema_slope_20",
        "ema_slope_50",
        "ema_alignment_score",
        "macd_hist_slope",
        "rsi_14_slope",
        "stoch_rsi_cross_up",
        "stoch_rsi_cross_down",
        "atr_pct",
        "atr_pct_rank_100",
        "bollinger_bandwidth_rank_100",
        "body_ratio",
        "upper_wick_ratio",
        "lower_wick_ratio",
        "close_location",
        "range_to_atr",
        "distance_from_ema20_atr",
        "distance_from_ema50_atr",
        "return_1",
        "return_2",
        "return_3",
        "return_6",
        "ret_1",
        "ret_2",
        "ret_3",
        "ret_6",
        "rolling_return_4",
        "rolling_return_8",
        "realized_vol_10",
        "realized_vol_20",
        "asset_id",
    }
    assert expected.issubset(out.columns)
    assert out["asset_id"].dropna().iloc[-1] == pytest.approx(1.0)
    assert "indicator_pullback" in FEATURE_REGISTRY


def test_indicator_pullback_features_require_explicit_dependencies() -> None:
    raw = _derived_frame().drop(
        columns=[
            "ema_20",
            "ema_50",
            "ema_100",
            "atr_14",
            "macd_hist",
            "rsi_14",
            "stoch_rsi_k",
            "stoch_rsi_d",
            "bollinger_bandwidth",
            "bollinger_percent_b",
        ]
    )

    with pytest.raises(KeyError, match="indicator_pullback_features"):
        add_indicator_pullback_features(raw, asset="US100")


def test_indicator_pullback_features_are_point_in_time_safe_under_future_mutation() -> None:
    frame = _derived_frame()
    baseline = add_indicator_pullback_features(frame, asset="XAUUSD")

    mutated = frame.copy()
    mutated.iloc[90:, mutated.columns.get_loc("close")] = 1000.0
    mutated.iloc[90:, mutated.columns.get_loc("macd_hist")] = -100.0
    changed = add_indicator_pullback_features(mutated, asset="XAUUSD")

    cols = ["return_1", "ret_1", "rolling_return_8", "ema_slope_20", "macd_hist_slope", "atr_pct_rank_100"]
    pd.testing.assert_frame_equal(baseline.iloc[:80][cols], changed.iloc[:80][cols])


def test_indicator_model_adaptive_pullback_detects_long_candidate() -> None:
    out, meta = build_indicator_model_adaptive_pullback_signal(_signal_frame())

    idx = out.index[1]
    assert out.loc[idx, "candidate_long"] == 1
    assert out.loc[idx, "candidate_short"] == 0
    assert out.loc[idx, "direction"] == 1
    assert out.loc[idx, "signal"] == 1
    assert out.loc[idx, "signal_candidate"] == 1
    assert meta["long_candidates"] == 1
    assert "indicator_model_adaptive_pullback" not in FEATURE_REGISTRY
    assert SIGNAL_REGISTRY["indicator_model_adaptive_pullback"] is indicator_model_adaptive_pullback_signal


def test_indicator_model_adaptive_pullback_detects_short_candidate() -> None:
    out, meta = build_indicator_model_adaptive_pullback_signal(_signal_frame())

    idx = out.index[3]
    assert out.loc[idx, "candidate_long"] == 0
    assert out.loc[idx, "candidate_short"] == 1
    assert out.loc[idx, "direction"] == -1
    assert out.loc[idx, "signal"] == -1
    assert out.loc[idx, "signal_candidate"] == 1
    assert meta["short_candidates"] == 1


def test_indicator_model_adaptive_pullback_no_signal_when_indicator_values_missing() -> None:
    frame = _signal_frame()
    frame.loc[frame.index[1], "adx_14"] = np.nan

    out, _ = build_indicator_model_adaptive_pullback_signal(frame)

    assert out.loc[frame.index[1], "signal_candidate"] == 0
    assert out.loc[frame.index[1], "direction"] == 0


def test_indicator_model_adaptive_pullback_missing_required_column_raises_clear_error() -> None:
    with pytest.raises(KeyError, match="adx_14"):
        build_indicator_model_adaptive_pullback_signal(_signal_frame().drop(columns=["adx_14"]))


def test_indicator_model_adaptive_pullback_no_signal_when_volatility_is_outside_filters() -> None:
    frame = _signal_frame()
    frame.loc[frame.index[1], "atr_pct_rank_100"] = 0.95

    out, _ = build_indicator_model_adaptive_pullback_signal(frame)

    assert out.loc[frame.index[1], "signal_candidate"] == 0
    assert out.loc[frame.index[1], "direction"] == 0


def test_indicator_model_adaptive_pullback_no_signal_when_trend_is_not_aligned() -> None:
    frame = _signal_frame()
    frame.loc[frame.index[1], "ema_50"] = 101.0

    out, _ = build_indicator_model_adaptive_pullback_signal(frame)

    assert out.loc[frame.index[1], "signal_candidate"] == 0
    assert out.loc[frame.index[1], "direction"] == 0


def test_meta_probability_side_signal_can_filter_by_expected_value_r() -> None:
    frame = pd.DataFrame(
        {
            "pred_prob": [0.45, 0.70, 0.70],
            "direction": [1.0, 1.0, -1.0],
            "signal_candidate": [1.0, 1.0, 1.0],
        }
    )

    signal = meta_probability_side_signal(
        frame,
        prob_col="pred_prob",
        side_col="direction",
        candidate_col="signal_candidate",
        threshold=0.40,
        min_expected_value_r=0.10,
        profit_barrier_r=1.4,
        stop_barrier_r=1.0,
        mode="long_short",
    )

    assert signal.tolist() == [0.0, 1.0, -1.0]


def test_candidate_signal_and_model_decision_are_separate() -> None:
    candidates, _ = build_indicator_model_adaptive_pullback_signal(_signal_frame())
    frame = candidates.copy()
    frame["pred_prob"] = 0.0
    frame.loc[frame.index[1], "pred_prob"] = 0.75

    final_signal = meta_probability_side_signal(
        frame,
        prob_col="pred_prob",
        side_col="direction",
        candidate_col="signal_candidate",
        threshold=0.60,
        min_expected_value_r=0.0,
        profit_barrier_r=1.4,
        stop_barrier_r=1.0,
        mode="long_short",
    )

    assert frame.loc[frame.index[1], "signal_candidate"] == 1
    assert frame.loc[frame.index[3], "signal_candidate"] == 1
    assert frame.loc[frame.index[1], "direction"] == 1
    assert frame.loc[frame.index[3], "direction"] == -1
    assert final_signal.loc[frame.index[1]] == pytest.approx(1.0)
    assert final_signal.loc[frame.index[3]] == pytest.approx(0.0)


def test_directional_triple_barrier_labels_long_and_short_profit_events() -> None:
    idx = pd.date_range("2024-01-01", periods=7, freq="30min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [100.2, 101.5, 100.2, 100.2, 100.2, 100.2, 100.2],
            "low": [99.8, 99.7, 99.8, 98.4, 99.8, 99.8, 99.8],
            "close": [100.0, 101.0, 100.0, 99.0, 100.0, 100.0, 100.0],
            "atr_14": [1.0] * 7,
            "direction": [1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            "signal_candidate": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=idx,
    )

    out, label_col, _, meta = build_directional_triple_barrier_target(
        frame,
        {
            "kind": "directional_triple_barrier",
            "direction_col": "direction",
            "candidate_col": "signal_candidate",
            "volatility_col": "atr_14",
            "profit_barrier_r": 1.4,
            "stop_barrier_r": 1.0,
            "vertical_barrier_bars": 2,
            "neutral_label": "drop",
            "add_r_multiple": True,
        },
    )

    assert label_col == "label"
    assert out.loc[idx[0], "label"] == pytest.approx(1.0)
    assert out.loc[idx[2], "label"] == pytest.approx(1.0)
    assert out.loc[idx[0], "label_hit_type"] == "profit"
    assert out.loc[idx[2], "label_hit_type"] == "profit"
    assert out.loc[idx[2], "dtb_oriented_r"] > 0.0
    assert meta["kind"] == "directional_triple_barrier"
    assert meta["candidate_rows"] == 2


def test_directional_triple_barrier_labels_long_and_short_stop_events() -> None:
    idx = pd.date_range("2024-01-01", periods=7, freq="30min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [100.0] * 7,
            "high": [100.2, 100.4, 100.2, 101.2, 100.2, 100.2, 100.2],
            "low": [99.8, 98.8, 99.8, 99.7, 99.8, 99.8, 99.8],
            "close": [100.0, 99.0, 100.0, 101.0, 100.0, 100.0, 100.0],
            "atr_14": [1.0] * 7,
            "direction": [1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            "signal_candidate": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        },
        index=idx,
    )

    out, _, _, meta = build_directional_triple_barrier_target(
        frame,
        {
            "kind": "directional_triple_barrier",
            "direction_col": "direction",
            "candidate_col": "signal_candidate",
            "volatility_col": "atr_14",
            "profit_barrier_r": 1.4,
            "stop_barrier_r": 1.0,
            "vertical_barrier_bars": 2,
            "neutral_label": "drop",
            "add_r_multiple": True,
        },
    )

    assert out.loc[idx[0], "label"] == pytest.approx(0.0)
    assert out.loc[idx[2], "label"] == pytest.approx(0.0)
    assert out.loc[idx[0], "label_hit_type"] == "stop"
    assert out.loc[idx[2], "label_hit_type"] == "stop"
    assert out.loc[idx[0], "dtb_oriented_r"] < 0.0
    assert out.loc[idx[2], "dtb_oriented_r"] < 0.0
    assert meta["stop_barrier_count"] == 2


def test_directional_triple_barrier_candidate_mask_does_not_use_future_label_availability() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="30min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0, 100.0],
            "high": [100.1, 100.1, 100.1, 100.1],
            "low": [99.9, 99.9, 99.9, 99.9],
            "close": [100.0, 100.0, 100.0, 100.0],
            "atr_14": [1.0, 1.0, 1.0, 1.0],
            "direction": [1.0, 0.0, 0.0, 0.0],
            "signal_candidate": [1.0, 0.0, 0.0, 0.0],
        },
        index=idx,
    )

    out, _, _, _ = build_directional_triple_barrier_target(
        frame,
        {
            "kind": "directional_triple_barrier",
            "direction_col": "direction",
            "candidate_col": "signal_candidate",
            "volatility_col": "atr_14",
            "profit_barrier_r": 1.4,
            "stop_barrier_r": 1.0,
            "vertical_barrier_bars": 2,
            "neutral_label": "drop",
        },
    )

    assert out.loc[idx[0], "label_candidate"] == pytest.approx(1.0)
    assert np.isnan(out.loc[idx[0], "label"])


def test_directional_triple_barrier_rejects_non_finite_barrier_params() -> None:
    frame = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": [100.1, 100.1, 100.1],
            "low": [99.9, 99.9, 99.9],
            "close": [100.0, 100.0, 100.0],
            "atr_14": [1.0, 1.0, 1.0],
            "direction": [1.0, 0.0, 0.0],
        }
    )

    with pytest.raises(ValueError, match="profit_barrier_r"):
        build_directional_triple_barrier_target(
            frame,
            {
                "kind": "directional_triple_barrier",
                "profit_barrier_r": np.nan,
                "volatility_col": "atr_14",
            },
        )


def test_indicator_model_adaptive_pullback_configs_load_and_link_optuna_paths() -> None:
    cfg = load_experiment_config("config/experiments/others/indicator_model_adaptive_pullback_base.yaml")
    feature_steps = [step["step"] for step in cfg["features"]]

    assert cfg["data"]["symbols"] == ["XAUUSD", "US100", "US30", "SPX500", "GER40"]
    assert "session_context" not in feature_steps
    assert "opening_range_breakout" not in feature_steps
    assert cfg["model"]["target"]["kind"] == "directional_triple_barrier"
    assert cfg["signals"]["kind"] == "meta_probability_side"

    search_space = load_search_space_yaml("config/optuna/indicator_model_adaptive_pullback_optuna.yaml")
    normalized = normalize_search_space(search_space)
    trial_cfg = prepare_trial_config(
        cfg,
        trial_params={"profit_barrier_r": 1.6},
        search_space=normalized,
    )

    assert trial_cfg["model"]["target"]["profit_barrier_r"] == pytest.approx(1.6)
    assert trial_cfg["signals"]["params"]["profit_barrier_r"] == pytest.approx(1.6)

    featured = apply_feature_steps(
        _derived_frame(180)[["open", "high", "low", "close"]],
        trial_cfg["features"],
        asset="US100",
    )
    assert "ema_20" in featured.columns
    assert "ema_slope_20" in featured.columns
    assert "distance_from_ema20_atr" in featured.columns
    assert "direction" in featured.columns
