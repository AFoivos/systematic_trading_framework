from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.experiments.orchestration.feature_stage import apply_signal_step
from src.experiments.registry import SIGNAL_REGISTRY
from src.signals.ema_rms_ppo_vwap_signal import (
    build_ema_rms_ppo_vwap_signal,
    ema_rms_ppo_vwap_signal,
)
from src.utils.config import load_experiment_config


EXPECTED_COLUMNS = {
    "ema_rms_bull_stack",
    "ema_rms_bear_stack",
    "ema_rms_fast_slope",
    "vwap_distance_atr",
    "vwap_reclaim",
    "vwap_reject",
    "vwap_rms_long_bias",
    "vwap_rms_short_bias",
    "ppo_hist",
    "ema_rms_long_setup",
    "ema_rms_short_setup",
    "signal_side",
    "signal_candidate",
}


def _frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=8, freq="30min", tz="UTC")
    return pd.DataFrame(
        {
            "close": [99.0, 99.5, 100.5, 101.0, 101.0, 100.5, 99.5, 99.0],
            "atr_14": [1.0] * 8,
            "ema_20__root_mean_square": [101.0, 101.2, 101.4, 101.6, 99.4, 99.2, 99.0, 98.8],
            "ema_50__root_mean_square": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "ema_100__root_mean_square": [99.0, 99.0, 99.0, 99.0, 101.0, 101.0, 101.0, 101.0],
            "vwap_20": [100.0, 100.0, 100.0, 100.5, 100.0, 100.0, 100.0, 100.0],
            "vwap_20__root_mean_square": [99.8, 99.8, 99.8, 99.8, 100.2, 100.2, 100.2, 100.2],
            "ppo": [0.01, 0.02, 0.03, 0.04, -0.01, -0.02, -0.03, -0.04],
            "ppo_signal": [0.00, 0.01, 0.02, 0.03, 0.00, -0.01, -0.02, -0.03],
        },
        index=idx,
    )


def test_ema_rms_ppo_vwap_signal_emits_long_and_short_events_and_is_registered() -> None:
    out, meta = build_ema_rms_ppo_vwap_signal(_frame())

    assert meta["kind"] == "ema_rms_ppo_vwap"
    assert EXPECTED_COLUMNS.issubset(out.columns)
    assert SIGNAL_REGISTRY["ema_rms_ppo_vwap"] is ema_rms_ppo_vwap_signal
    assert out["signal_side"].tolist() == [0, 0, 1, 0, 0, 0, -1, 0]
    assert out["signal_candidate"].sum() == 2


def test_ema_rms_ppo_vwap_filters_are_independent_ablations() -> None:
    frame = _frame()
    frame.loc[frame.index[2], "vwap_20__root_mean_square"] = 100.1
    frame.loc[frame.index[2], "ema_20__root_mean_square"] = 101.0

    base, _ = build_ema_rms_ppo_vwap_signal(frame)
    vwap_rms, _ = build_ema_rms_ppo_vwap_signal(frame, {"require_vwap_rms_filter": True})
    slope, _ = build_ema_rms_ppo_vwap_signal(frame, {"require_rms_slope_filter": True})

    assert base.loc[frame.index[2], "signal_side"] == 1
    assert vwap_rms.loc[frame.index[2], "signal_side"] == 0
    assert slope.loc[frame.index[2], "signal_side"] == 0


def test_ema_rms_ppo_vwap_signal_is_causal_under_future_mutations() -> None:
    frame = _frame()
    baseline, _ = build_ema_rms_ppo_vwap_signal(frame)
    mutated = frame.copy()
    mutated.loc[mutated.index[4]:, ["close", "ema_20__root_mean_square", "ppo"]] = [
        [200.0, 200.0, 1.0],
        [201.0, 201.0, 1.0],
        [202.0, 202.0, 1.0],
        [203.0, 203.0, 1.0],
    ]

    changed, _ = build_ema_rms_ppo_vwap_signal(mutated)

    cutoff = frame.index[3]
    pd.testing.assert_frame_equal(
        baseline.loc[:cutoff, sorted(EXPECTED_COLUMNS)],
        changed.loc[:cutoff, sorted(EXPECTED_COLUMNS)],
    )


def test_apply_signal_step_supports_ema_rms_ppo_vwap() -> None:
    out = apply_signal_step(_frame(), {"kind": "ema_rms_ppo_vwap"})

    assert out["signal_candidate"].sum() == 2


@pytest.mark.parametrize(
    ("filename", "vwap_rms_filter", "slope_filter"),
    [
        ("spx500_30m_ema_rms_ppo_vwap_base.yaml", False, False),
        ("spx500_30m_ema_rms_ppo_vwap_vwap_rms_filter.yaml", True, False),
        ("spx500_30m_ema_rms_ppo_vwap_slope_filter.yaml", False, True),
    ],
)
def test_spx500_ema_rms_ppo_vwap_configs_load_without_a_model(
    filename: str,
    vwap_rms_filter: bool,
    slope_filter: bool,
) -> None:
    path = Path("config/experiments/ema_rms_ppo_vwap") / filename
    cfg = load_experiment_config(path)

    assert cfg["model"]["kind"] == "none"
    assert cfg["signals"]["kind"] == "ema_rms_ppo_vwap"
    assert cfg["signals"]["params"]["require_vwap_rms_filter"] is vwap_rms_filter
    assert cfg["signals"]["params"]["require_rms_slope_filter"] is slope_filter
    assert cfg["target"]["kind"] == "triple_barrier"
    assert cfg["target"]["candidate_col"] == "signal_candidate"
    assert cfg["backtest"]["engine"] == "manual_barrier"
    assert cfg["backtest"]["signal_col"] == "signal_side"
    assert cfg["backtest"]["allow_short"] is True
