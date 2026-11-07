from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.experiments.optuna_search import (
    load_optuna_spec_yaml,
    load_search_space_yaml,
    prepare_trial_config,
    validate_search_space_feature_contract,
)
from src.experiments.registry import FEATURE_REGISTRY, SIGNAL_REGISTRY
from src.experiments.support.baseline_diagnostics import (
    compute_baseline_vwap_rms_ema_ppo_mfi_atr_diagnostics,
)
from src.utils.config import load_experiment_config
from src.utils.config_validation import validate_resolved_config


BASELINE_CONFIG = Path("config/experiments/baseline_vwap_rms_ema_ppo_mfi_atr_30m.yaml")
ABLATION_CONFIGS = [
    Path("config/experiments/baseline_without_ppo.yaml"),
    Path("config/experiments/baseline_without_mfi.yaml"),
    Path("config/experiments/baseline_without_ema100_regime.yaml"),
    Path("config/experiments/baseline_without_vwap_rms_cross.yaml"),
    Path("config/experiments/baseline_without_atr_exit.yaml"),
    Path("config/experiments/baseline_entry_delay_1.yaml"),
    Path("config/experiments/baseline_entry_delay_2.yaml"),
]
OPTUNA_CONFIG = Path("config/optuna/baseline_vwap_rms_ema_ppo_mfi_atr_30m_threshold_search.yaml")
BASELINE_FEATURES = {
    "returns",
    "trend",
    "vwap",
    "ppo",
    "mfi",
    "atr",
    "volatility_regime",
    "feature_transforms",
}
FORBIDDEN_FEATURES = {
    "hmm_regime",
    "shannon_entropy",
    "permutation_entropy",
    "fractal_dimension",
    "hilbert_transform",
    "support_resistance",
    "support_resistance_v2",
    "macro_context",
    "order_flow_imbalance",
    "vpin",
}


def test_baseline_config_loads_and_uses_registered_existing_features() -> None:
    cfg = load_experiment_config(BASELINE_CONFIG)
    feature_steps = {step["step"] for step in cfg["features"]}

    assert cfg["strategy"]["name"] == "baseline_vwap_rms_ema_ppo_mfi_atr"
    assert cfg["model"]["kind"] == "none"
    assert cfg["signals"]["kind"] == "vwap_rms_ema_cross_long"
    assert cfg["signals"]["params"]["use_mfi_confirmation"] is True
    assert cfg["signals"]["params"]["entry_delay_bars"] == 0
    assert cfg["backtest"]["engine"] == "portfolio_barrier"
    assert cfg["backtest"]["vertical_barrier_bars"] is None
    assert cfg["backtest"]["profit_barrier_r"] == pytest.approx(4.25)
    assert cfg["backtest"]["stop_barrier_r"] == pytest.approx(3.0)
    assert BASELINE_FEATURES.issubset(feature_steps)
    assert feature_steps.isdisjoint(FORBIDDEN_FEATURES)
    assert all(step in FEATURE_REGISTRY for step in feature_steps)
    assert cfg["signals"]["kind"] in SIGNAL_REGISTRY
    validate_resolved_config(cfg)


@pytest.mark.parametrize("path", ABLATION_CONFIGS)
def test_baseline_ablation_configs_load_and_validate(path: Path) -> None:
    cfg = load_experiment_config(path)

    assert cfg["strategy"]["name"].startswith("baseline_")
    assert cfg["signals"]["kind"] == "vwap_rms_ema_cross_long"
    validate_resolved_config(cfg)


def test_baseline_ablation_configs_disable_only_the_intended_gate() -> None:
    without_ppo = load_experiment_config("config/experiments/baseline_without_ppo.yaml")
    without_mfi = load_experiment_config("config/experiments/baseline_without_mfi.yaml")
    without_regime = load_experiment_config("config/experiments/baseline_without_ema100_regime.yaml")
    without_cross = load_experiment_config("config/experiments/baseline_without_vwap_rms_cross.yaml")
    without_atr = load_experiment_config("config/experiments/baseline_without_atr_exit.yaml")
    delay_1 = load_experiment_config("config/experiments/baseline_entry_delay_1.yaml")
    delay_2 = load_experiment_config("config/experiments/baseline_entry_delay_2.yaml")

    assert without_ppo["signals"]["params"]["use_ppo_confirmation"] is False
    assert without_mfi["signals"]["params"]["use_mfi_confirmation"] is False
    assert without_regime["signals"]["params"]["use_ema_regime"] is False
    assert without_cross["signals"]["params"]["use_vwap_rms_cross"] is False
    assert without_atr["backtest"]["engine"] == "vectorized"
    assert without_atr["backtest"]["profit_barrier_r"] is None
    assert without_atr["backtest"]["stop_barrier_r"] is None
    assert delay_1["signals"]["params"]["entry_delay_bars"] == 1
    assert delay_2["signals"]["params"]["entry_delay_bars"] == 2


def test_baseline_optuna_search_space_is_limited_to_requested_knobs() -> None:
    spec = load_optuna_spec_yaml(OPTUNA_CONFIG)
    search_space = load_search_space_yaml(OPTUNA_CONFIG)
    base_cfg = load_experiment_config(spec["base_config"])
    validate_search_space_feature_contract(base_cfg, search_space)

    names = {dimension.name for dimension in search_space}
    assert names == {
        "ppo_hist_threshold",
        "mfi_lower_threshold",
        "mfi_upper_threshold",
        "atr_stop_multiplier",
        "atr_take_profit_multiplier",
        "vwap_rms_window",
        "ema_rms_window",
        "entry_delay_bars",
    }
    constraints = {constraint.metric_path: constraint for constraint in spec["objective"].constraints}
    assert constraints["evaluation.primary_summary.profit_factor"].threshold == pytest.approx(1.25)
    assert constraints["evaluation.primary_summary.sharpe"].threshold == pytest.approx(1.0)
    assert constraints["evaluation.primary_summary.cost_to_gross_pnl"].threshold == pytest.approx(0.70)

    trial_params = {}
    for dimension in search_space:
        if dimension.kind == "categorical":
            trial_params[dimension.name] = list(dimension.choices or [])[0]
        elif dimension.kind == "int":
            trial_params[dimension.name] = int(dimension.low)
        else:
            trial_params[dimension.name] = float(dimension.low)
    trial_cfg = prepare_trial_config(base_cfg, trial_params=trial_params, search_space=search_space)
    validate_resolved_config(trial_cfg)


def test_baseline_diagnostics_return_expected_keys() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="30min", tz="UTC")
    asset_frames = {
        "SPX500": pd.DataFrame(
            {
                "signal_side": [1, 0, 1, 0],
                "volatility_regime": [0.0, 1.0, 2.0, 1.0],
            },
            index=idx,
        )
    }
    trades = pd.DataFrame(
        {
            "asset": ["SPX500", "SPX500"],
            "side": ["long", "short"],
            "signal_timestamp": [idx[0], idx[2]],
            "entry_timestamp": [idx[1], idx[3]],
            "gross_return": [0.02, -0.01],
            "net_return": [0.018, -0.012],
            "cost": [0.002, 0.002],
            "realized_r": [1.5, -1.0],
            "atr_at_signal": [10.0, 20.0],
        }
    )
    performance = SimpleNamespace(
        summary={
            "gross_pnl": 0.01,
            "net_pnl": 0.006,
            "total_cost": 0.004,
            "cost_to_gross_pnl": 0.4,
        },
        trades=trades,
    )

    diagnostics = compute_baseline_vwap_rms_ema_ppo_mfi_atr_diagnostics(
        asset_frames,
        performance=performance,
    )

    assert set(diagnostics) == {
        "primary",
        "trade_count_by_asset",
        "performance_by_asset",
        "performance_by_side",
        "performance_by_year",
        "performance_by_volatility_regime",
    }
    assert diagnostics["primary"]["trade_count"] == 2
    assert diagnostics["trade_count_by_asset"] == {"SPX500": 2}
    assert diagnostics["performance_by_side"]["long"]["average_r"] == pytest.approx(1.5)
    assert diagnostics["performance_by_year"]["2024"]["median_r"] == pytest.approx(0.25)
    assert "0" in diagnostics["performance_by_volatility_regime"]
    assert "2" in diagnostics["performance_by_volatility_regime"]
