from __future__ import annotations

from src.utils.config import load_experiment_config


def test_ftmo_swing_lightgbm_alpha_meta_config_loads_with_staggered_stage_contract() -> None:
    cfg = load_experiment_config(
        "config/experiments/ftmo_fx_swing_panel_4pair_lightgbm_alpha_meta_v1.yaml"
    )

    assert cfg["data"]["symbols"] == ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY"]
    assert sorted(cfg["data"]["storage"]["load_paths"]) == ["AUDUSD", "EURUSD", "GBPUSD", "USDJPY"]

    stages = cfg["model_stages"]
    assert [stage["name"] for stage in stages] == [
        "alpha_regressor",
        "meta_logreg_baseline",
        "meta_lightgbm_main",
    ]
    assert stages[0]["kind"] == "lightgbm_regressor"
    assert stages[1]["kind"] == "logistic_regression_clf"
    assert stages[2]["kind"] == "lightgbm_clf"

    assert stages[0]["pred_ret_col"] == "alpha_pred_ret"
    assert stages[0]["pred_prob_col"] == "alpha_pred_prob"
    assert stages[1]["pred_prob_col"] == "baseline_meta_prob"
    assert stages[2]["pred_prob_col"] == "pred_prob"
    assert stages[2]["pred_is_oos_col"] == "pred_is_oos"

    # The alpha stage must start earlier than the meta stages so downstream training rows can
    # consume upstream OOS alpha forecasts without leakage.
    assert stages[0]["split"]["train_size"] < stages[1]["split"]["train_size"]
    assert stages[1]["split"]["train_size"] == stages[2]["split"]["train_size"]

    assert cfg["signals"]["kind"] == "meta_probability_side"
    assert cfg["signals"]["params"]["side_col"] == "primary_side"
    assert cfg["signals"]["params"]["candidate_col"] == "label_candidate"
    assert cfg["backtest"]["signal_col"] == "signal_meta_side"

    assert cfg["risk"]["sizing"]["kind"] == "ftmo_risk_per_trade"
    assert cfg["risk"]["sizing"]["confidence_mode"] == "meta_success"
    assert cfg["risk"]["portfolio_guard"]["enabled"] is True
    assert cfg["portfolio"]["enabled"] is True


def test_ftmo_swing_lightgbm_alpha_meta_barrier_v2_config_keeps_barrier_contract_aligned() -> None:
    cfg = load_experiment_config(
        "config/experiments/ftmo_fx_swing_panel_4pair_lightgbm_alpha_meta_barrier_v2.yaml"
    )

    assert cfg["backtest"]["engine"] == "portfolio_barrier"
    assert cfg["backtest"]["signal_col"] == "signal_meta_side"
    assert cfg["backtest"]["volatility_col"] == "atr_14"
    assert cfg["backtest"]["profit_barrier_r"] == cfg["model_stages"][2]["target"]["profit_barrier_r"]
    assert cfg["backtest"]["stop_barrier_r"] == cfg["model_stages"][2]["target"]["stop_barrier_r"]
    assert cfg["backtest"]["vertical_barrier_bars"] == cfg["model_stages"][2]["target"]["vertical_barrier_bars"]
    assert cfg["backtest"]["entry_price_mode"] == cfg["model_stages"][2]["target"]["entry_price_mode"]
    assert cfg["backtest"]["tie_break"] == cfg["model_stages"][2]["target"]["tie_break"]
    assert cfg["backtest"]["min_holding_bars"] == 0

    assert cfg["risk"]["sizing"]["kind"] == "ftmo_risk_per_trade"
    assert cfg["risk"]["portfolio_guard"]["enabled"] is False
    assert cfg["risk"]["drawdown_sizing"]["enabled"] is False


def test_ftmo_swing_lightgbm_alpha_meta_barrier_v3_extends_meta_oos_coverage_only() -> None:
    cfg = load_experiment_config(
        "config/experiments/ftmo_fx_swing_panel_4pair_lightgbm_alpha_meta_barrier_v3.yaml"
    )

    stages = cfg["model_stages"]
    assert stages[0]["name"] == "alpha_regressor"
    assert stages[1]["name"] == "meta_logreg_baseline"
    assert stages[2]["name"] == "meta_lightgbm_main"

    assert stages[0]["split"]["max_folds"] == 20
    assert stages[1]["split"]["max_folds"] == 20
    assert stages[2]["split"]["max_folds"] == 20

    assert cfg["backtest"]["engine"] == "portfolio_barrier"
    assert cfg["backtest"]["profit_barrier_r"] == stages[2]["target"]["profit_barrier_r"]
    assert cfg["backtest"]["stop_barrier_r"] == stages[2]["target"]["stop_barrier_r"]
    assert cfg["backtest"]["vertical_barrier_bars"] == stages[2]["target"]["vertical_barrier_bars"]
    assert cfg["backtest"]["entry_price_mode"] == stages[2]["target"]["entry_price_mode"]
    assert cfg["signals"]["params"]["threshold"] == 0.56
    assert cfg["signals"]["params"]["min_expected_value_r"] == 0.08
    assert cfg["risk"]["sizing"]["kind"] == "ftmo_risk_per_trade"


def test_ftmo_swing_singleasset_eurusd_m15_lightgbm_alpha_meta_barrier_v3_loads() -> None:
    cfg = load_experiment_config(
        "config/experiments/ftmo_fx_swing_singleasset_eurusd_m15_lightgbm_alpha_meta_barrier_v3.yaml"
    )

    assert cfg["strategy"]["timeframe"] == "15m"
    assert cfg["strategy"]["assets"] == ["EURUSD"]
    assert cfg["data"]["interval"] == "15m"
    assert cfg["data"]["symbol"] == "EURUSD"
    assert str(cfg["data"]["storage"]["load_path"]).endswith("/data/processed/eurusd_m15.csv")

    mtf_cfg = next(step["params"] for step in cfg["features"] if step["step"] == "multi_timeframe")
    pullback_cfg = next(step["params"] for step in cfg["features"] if step["step"] == "indicator_pullback")

    assert mtf_cfg["base_interval_minutes"] == 15
    assert pullback_cfg["asset_vocab"] == ["EURUSD"]
    assert cfg["backtest"]["engine"] == "portfolio_barrier"
    assert cfg["backtest"]["periods_per_year"] == 24192
    assert cfg["portfolio"]["enabled"] is True
    assert cfg["portfolio"]["asset_groups"] == {"EURUSD": "usd_majors"}
