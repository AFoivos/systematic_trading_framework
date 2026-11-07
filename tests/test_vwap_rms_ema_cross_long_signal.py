from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.experiments.orchestration.feature_stage import apply_signal_step
from src.experiments.registry import SIGNAL_REGISTRY
from src.signals.vwap_rms_ema_cross_long_signal import (
    build_vwap_rms_ema_cross_long_signal,
    vwap_rms_ema_cross_long_signal,
)
from src.utils.config import load_experiment_config


EXPECTED_COLUMNS = {
    "ema_50_above_ema_100",
    "vwap_rms_cross_above_ema_50_rms",
    "ppo_hist",
    "ppo_hist_positive",
    "ppo_above_signal",
    "vwap_rms_ema_cross_long_setup",
    "signal_side",
    "signal_candidate",
}


def _frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=7, freq="30min", tz="UTC")
    return pd.DataFrame(
        {
            "ema_50": [100.0, 100.0, 100.0, 98.0, 98.0, 101.0, 101.0],
            "ema_100": [99.0, 99.0, 99.0, 99.0, 99.0, 100.0, 100.0],
            "ema_50__root_mean_square": [100.0] * 7,
            "vwap_20__root_mean_square": [99.0, 99.5, 100.5, 99.5, 100.5, 99.5, 100.5],
            "ppo": [0.00, 0.01, 0.02, 0.01, 0.02, -0.01, 0.02],
            "ppo_signal": [0.00, 0.00, 0.01, 0.00, 0.01, 0.00, 0.01],
        },
        index=idx,
    )


def test_vwap_rms_ema_cross_long_signal_emits_only_regime_confirmed_crosses() -> None:
    out, meta = build_vwap_rms_ema_cross_long_signal(_frame())

    assert meta["kind"] == "vwap_rms_ema_cross_long"
    assert EXPECTED_COLUMNS.issubset(out.columns)
    assert SIGNAL_REGISTRY["vwap_rms_ema_cross_long"] is vwap_rms_ema_cross_long_signal
    assert out["signal_side"].tolist() == [0, 0, 1, 0, 0, 0, 1]
    assert out["signal_candidate"].sum() == 2
    assert out.loc[out.index[4], "ema_50_above_ema_100"] == 0


def test_vwap_rms_ema_cross_long_signal_applies_configurable_ppo_hist_min() -> None:
    frame = _frame()
    frame.loc[frame.index[2], "ppo"] = 0.005
    out, meta = build_vwap_rms_ema_cross_long_signal(frame, {"ppo_hist_min": -0.01})

    assert meta["ppo_hist_min"] == -0.01
    assert out.loc[frame.index[2], "ppo_above_signal"] == 0
    assert out.loc[frame.index[2], "signal_candidate"] == 1

    filtered, _ = build_vwap_rms_ema_cross_long_signal(frame, {"ppo_hist_min": 0.015})

    assert filtered["signal_candidate"].sum() == 0


def test_vwap_rms_ema_cross_long_signal_is_causal_under_future_mutations() -> None:
    frame = _frame()
    baseline, _ = build_vwap_rms_ema_cross_long_signal(frame)
    mutated = frame.copy()
    mutated.loc[mutated.index[4]:, ["ema_50", "vwap_20__root_mean_square", "ppo"]] = [
        [200.0, 200.0, 1.0],
        [201.0, 201.0, 1.0],
        [202.0, 202.0, 1.0],
    ]

    changed, _ = build_vwap_rms_ema_cross_long_signal(mutated)

    cutoff = frame.index[3]
    pd.testing.assert_frame_equal(
        baseline.loc[:cutoff, sorted(EXPECTED_COLUMNS)],
        changed.loc[:cutoff, sorted(EXPECTED_COLUMNS)],
    )


def test_apply_signal_step_supports_vwap_rms_ema_cross_long() -> None:
    out = apply_signal_step(_frame(), {"kind": "vwap_rms_ema_cross_long"})

    assert out["signal_candidate"].sum() == 2


def test_spx500_vwap_rms_ema_cross_long_config_loads_without_a_model() -> None:
    path = Path(
        "config/experiments/ema_rms_ppo_vwap/"
        "spx500_30m_vwap_rms_cross_ema50_regime_3atr_no_time_exit.yaml"
    )
    cfg = load_experiment_config(path)

    assert cfg["model"]["kind"] == "none"
    assert cfg["signals"]["kind"] == "vwap_rms_ema_cross_long"
    assert cfg["signals"]["params"]["ppo_hist_min"] == 0.0
    assert cfg["target"]["kind"] == "triple_barrier"
    assert cfg["target"]["upper_mult"] == 3.0
    assert cfg["target"]["lower_mult"] == 3.0
    assert cfg["backtest"]["engine"] == "manual_barrier"
    assert cfg["backtest"]["allow_short"] is False
    assert cfg["backtest"]["take_profit_r"] == 3.0
    assert cfg["backtest"]["stop_loss_r"] == 3.0
    assert cfg["backtest"]["max_holding_bars"] is None
