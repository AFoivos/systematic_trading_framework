from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import yaml

from src.experiments.orchestration.feature_stage import apply_feature_steps
from src.experiments.runner import run_experiment
from src.experiments.support.trial0041_alpha_lab import (
    LAB_ROOT,
    LabContractError,
    _assert_feature_denylist,
    first_stage_specs,
    generate_lab_configs,
    list_lab_yaml_paths,
    validate_lab_configs,
)


def _synthetic_ohlcv(rows: int = 520) -> pd.DataFrame:
    index = pd.date_range("2020-01-01", periods=rows, freq="30min")
    rng = np.random.default_rng(7)
    changes = rng.normal(loc=0.0002, scale=0.004, size=rows)
    close = 1_000.0 * np.cumprod(1.0 + changes)
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1.0 + 0.001)
    low = np.minimum(open_, close) * (1.0 - 0.001)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": rng.uniform(1.0, 10.0, size=rows)},
        index=index,
    )


def test_trial0041_lab_matrix_has_declared_counts_and_valid_configs() -> None:
    generate_lab_configs()
    specs = first_stage_specs()

    assert len(specs) == 54
    assert len({spec.experiment_id for spec in specs}) == 54
    assert len(list_lab_yaml_paths()) == 55

    validation = validate_lab_configs()
    assert set(validation["status"]) == {"valid"}


def test_trial0041_feature_addition_is_prefix_causal() -> None:
    generate_lab_configs()
    config_path = LAB_ROOT / "03_feature_additions/ethusd_30m_trial0041_featadd_vwap_distance_v1.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    raw = _synthetic_ohlcv()

    full = apply_feature_steps(raw, cfg["features"], asset="ETHUSD")
    prefix_raw = raw.iloc[:350]
    prefix = apply_feature_steps(prefix_raw, cfg["features"], asset="ETHUSD")

    pd.testing.assert_series_equal(
        full.loc[prefix_raw.index, "close_over_vwap_48"],
        prefix["close_over_vwap_48"],
        check_names=False,
    )


def test_trial0041_model_feature_denylist_blocks_target_diagnostics() -> None:
    generate_lab_configs()
    config_path = LAB_ROOT / "00_baseline/ethusd_30m_trial_0041_baseline_local_replay.yaml"
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    bad = deepcopy(cfg)
    bad["model"]["feature_cols"].append("target_future_return_h24_atr")

    with pytest.raises(LabContractError, match="denylist"):
        _assert_feature_denylist(bad)


def test_trial0041_selected_strategy_backtest_smoke(tmp_path) -> None:
    """A selected-Lab contract runs through public OOS pipeline on deterministic bars."""
    raw = _synthetic_ohlcv()
    csv_path = tmp_path / "ethusd_30m.csv"
    raw.reset_index(names="timestamp").to_csv(csv_path, index=False)

    config = {
        "data": {
            "source": "dukascopy_csv",
            "interval": "30m",
            "symbol": "ETHUSD",
            "storage": {"mode": "cached_only", "dataset_id": "trial0041_lab_smoke", "load_path": str(csv_path), "save_processed": False},
        },
        "features": [
            {"step": "returns", "params": {"log": False, "col_name": "close_ret"}, "outputs": {}, "enabled": True},
            {"step": "volatility", "params": {"returns_col": "close_ret", "rolling_windows": [24], "ewma_spans": []}, "outputs": {}, "enabled": True},
            {"step": "trend", "params": {"price_col": "close", "sma_windows": [], "ema_spans": [24], "add_ratios": False}, "outputs": {}, "enabled": True},
            {"step": "atr", "params": {"high_col": "high", "low_col": "low", "close_col": "close", "window": 24, "windows": [24], "method": "wilder", "atr_col": "atr_24"}, "outputs": {}, "enabled": True},
        ],
        "model": {
            "kind": "lightgbm_regressor",
            "params": {"n_estimators": 30, "learning_rate": 0.08, "max_depth": 3, "num_leaves": 7, "min_child_samples": 20, "random_state": 7, "n_jobs": 1, "verbosity": -1},
            "outputs": {"pred_ret_col": "pred_ret", "pred_prob_col": "pred_prob", "pred_is_oos_col": "pred_is_oos"},
            "preprocessing": {"scaler": "none"},
            "calibration": {},
        "feature_cols": ["close_ret", "vol_rolling_24", "close_ema_24", "atr_24"],
            "target": {"kind": "future_return_regression", "price_col": "close", "returns_col": "close_ret", "returns_type": "simple", "horizon_bars": 4, "normalize_by_volatility": True, "volatility_col": "atr_24", "clip": [-4.0, 4.0], "fwd_col": "target_smoke", "label_col": "target_smoke"},
            "split": {"method": "purged", "train_size": 240, "test_size": 80, "step_size": 80, "expanding": True, "max_folds": 2, "purge_bars": 4, "embargo_bars": 4},
            "runtime": {}, "env": {}, "use_features": True,
        },
        "signals": {"kind": "forecast_threshold", "params": {"forecast_col": "pred_ret", "signal_col": "signal_smoke", "upper": 0.0, "lower": 0.0, "mode": "long_short", "activation_filters": []}, "outputs": {}},
        "runtime": {"seed": 7, "repro_mode": "strict", "deterministic": True, "threads": 1},
        "risk": {"cost_per_turnover": 0.0001, "slippage_per_turnover": 0.0, "target_vol": None, "max_leverage": 1.0, "dd_guard": {"enabled": False}},
        "backtest": {"engine": "vectorized", "returns_col": "close_ret", "signal_col": "signal_smoke", "periods_per_year": 17520, "returns_type": "simple", "missing_return_policy": "raise_if_exposed", "min_holding_bars": 4, "subset": "test", "allow_short": True},
        "portfolio": {"enabled": False}, "monitoring": {"enabled": False}, "diagnostics": {"enabled": False}, "execution": {"enabled": False},
        "logging": {"enabled": False, "run_name": "trial0041_lab_smoke", "output_dir": "logs/experiments/trial0041_lab_smoke", "stage_tails": {"enabled": False, "stdout": False, "report": False, "limit": 10, "max_columns": 16, "max_assets": 3}},
        "strategy": {"name": "trial0041_lab_smoke", "timeframe": "30m", "assets": ["ETHUSD"]},
        "validation": {"method": "purged_walk_forward", "purge_bars": 4, "embargo_bars": 4}, "evaluation": {"strict_oos_only": True},
    }
    config_path = tmp_path / "trial0041_lab_smoke.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    result = run_experiment(config_path)

    assert result.evaluation["oos_rows"] > 0
    assert result.backtest.returns.notna().any()
