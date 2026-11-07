from __future__ import annotations

import pandas as pd
import pytest

from src.backtesting.engine import run_backtest
from src.experiments.support.forecast_alpha_diagnostics import (
    build_fold_backtest_diagnostics,
    build_forecast_baseline_diagnostics,
    build_forecast_threshold_grid_diagnostics,
    build_regime_performance_diagnostics,
)


def _frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=12, freq="30min")
    return pd.DataFrame(
        {
            "close_ret": [0.01, -0.005, 0.004, 0.006, -0.002, 0.003, -0.004, 0.005, 0.002, -0.003, 0.004, -0.002],
            "pred_ret": [0.8, -0.8, 0.1, 1.1, -1.1, 0.2, 0.6, -0.6, 0.0, 1.3, -1.3, 0.4],
            "pred_is_oos": [False, False, False, False, True, True, True, True, True, True, True, True],
            "signal": [0, 0, 0, 0, -1, 0, 1, -1, 0, 1, -1, 0],
            "atr_pct_rank_192": [0.1, 0.3, 0.9, 0.4, 0.15, 0.5, 0.7, 0.9, 0.25, 0.6, 0.8, 0.1],
            "bollinger_bandwidth_rank_192": [0.2, 0.4, 0.8, 0.9, 0.3, 0.6, 0.7, 0.95, 0.2, 0.5, 0.8, 0.4],
            "ema_trend_48_192": [-0.1, 0.2, 0.3, -0.2, -0.1, 0.1, 0.2, -0.3, 0.1, 0.4, -0.2, 0.0],
            "ret_48": [-0.01, 0.02, 0.01, -0.02, -0.01, 0.02, 0.03, -0.01, 0.01, 0.02, -0.02, 0.0],
            "range_to_atr": [0.5, 1.0, 2.0, 1.5, 0.4, 0.8, 1.2, 2.5, 0.6, 1.1, 1.8, 0.7],
        },
        index=idx,
    )


def _cfg() -> dict[str, object]:
    return {
        "backtest": {
            "signal_col": "signal",
            "returns_col": "close_ret",
            "returns_type": "simple",
            "periods_per_year": 17_520,
        },
        "risk": {"cost_per_turnover": 0.0001, "max_leverage": 1.0, "dd_guard": {"enabled": False}},
        "signals": {"params": {"forecast_col": "pred_ret"}},
        "diagnostics": {
            "baselines": {"enabled": True, "random_seed": 1},
            "threshold_grid": {"enabled": True, "forecast_col": "pred_ret", "symmetric_thresholds": [0.5, 1.0]},
            "regime_performance": {"enabled": True},
        },
    }


def _meta() -> dict[str, object]:
    return {
        "pred_is_oos_col": "pred_is_oos",
        "folds": [
            {"fold": 0, "test_start": 4, "test_end": 8},
            {"fold": 1, "test_start": 8, "test_end": 12},
        ],
    }


def test_forecast_alpha_diagnostics_build_expected_sections() -> None:
    frame = _frame()
    cfg = _cfg()
    meta = _meta()

    baselines = build_forecast_baseline_diagnostics(frame, cfg=cfg, model_meta=meta)
    grid = build_forecast_threshold_grid_diagnostics(frame, cfg=cfg, model_meta=meta)
    folds = build_fold_backtest_diagnostics(frame, cfg=cfg, model_meta=meta)
    regimes = build_regime_performance_diagnostics(frame, cfg=cfg, model_meta=meta)

    assert {row["name"] for row in baselines["rows"]} >= {
        "model_strategy",
        "buy_and_hold",
        "random_sign_same_rate",
        "volatility_regime_only",
        "simple_trend",
    }
    assert [row["upper"] for row in grid["rows"]] == [0.5, 1.0]
    assert folds["summary"]["fold_count"] == 2.0
    assert "worst_3_fold_average_return" in folds["summary"]
    assert {row["feature"] for row in regimes["rows"]} >= {"atr_pct_rank_192", "ema_trend_48_192"}


def test_forecast_baseline_model_strategy_applies_min_holding_bars() -> None:
    idx = pd.date_range("2024-02-01", periods=8, freq="30min")
    frame = pd.DataFrame(
        {
            "close_ret": [0.0, 0.03, -0.02, 0.03, -0.02, 0.03, -0.02, 0.03],
            "signal": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            "pred_is_oos": [True] * 8,
        },
        index=idx,
    )
    cfg = {
        "backtest": {
            "signal_col": "signal",
            "returns_col": "close_ret",
            "returns_type": "simple",
            "periods_per_year": 17_520,
            "min_holding_bars": 3,
        },
        "risk": {
            "cost_per_turnover": 0.0,
            "slippage_per_turnover": 0.0,
            "max_leverage": 1.0,
            "dd_guard": {"enabled": False},
        },
        "diagnostics": {"baselines": {"enabled": True, "random_seed": 1}},
    }
    meta = {"pred_is_oos_col": "pred_is_oos"}

    diagnostics = build_forecast_baseline_diagnostics(frame, cfg=cfg, model_meta=meta)
    model_row = next(row for row in diagnostics["rows"] if row["name"] == "model_strategy")
    expected = run_backtest(
        frame,
        signal_col="signal",
        returns_col="close_ret",
        returns_type="simple",
        max_leverage=1.0,
        dd_guard=False,
        periods_per_year=17_520,
        min_holding_bars=3,
    ).summary
    without_holding = run_backtest(
        frame,
        signal_col="signal",
        returns_col="close_ret",
        returns_type="simple",
        max_leverage=1.0,
        dd_guard=False,
        periods_per_year=17_520,
        min_holding_bars=0,
    ).summary

    assert model_row["cumulative_return"] == pytest.approx(expected["cumulative_return"])
    assert model_row["total_turnover"] == pytest.approx(expected["total_turnover"])
    assert model_row["cumulative_return"] != pytest.approx(without_holding["cumulative_return"])


def test_forecast_threshold_grid_applies_min_holding_bars() -> None:
    idx = pd.date_range("2024-02-01", periods=8, freq="30min")
    frame = pd.DataFrame(
        {
            "close_ret": [0.0, 0.03, -0.02, 0.03, -0.02, 0.03, -0.02, 0.03],
            "pred_ret": [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            "pred_is_oos": [True] * 8,
        },
        index=idx,
    )
    cfg = {
        "backtest": {
            "signal_col": "signal",
            "returns_col": "close_ret",
            "returns_type": "simple",
            "periods_per_year": 17_520,
            "min_holding_bars": 3,
        },
        "risk": {
            "cost_per_turnover": 0.0,
            "slippage_per_turnover": 0.0,
            "max_leverage": 1.0,
            "dd_guard": {"enabled": False},
        },
        "signals": {"params": {"forecast_col": "pred_ret"}},
        "diagnostics": {
            "threshold_grid": {"enabled": True, "forecast_col": "pred_ret", "symmetric_thresholds": [0.5]},
        },
    }
    meta = {"pred_is_oos_col": "pred_is_oos"}

    diagnostics = build_forecast_threshold_grid_diagnostics(frame, cfg=cfg, model_meta=meta)
    row = diagnostics["rows"][0]
    direct = frame.copy()
    direct["threshold_grid_signal_0"] = direct["pred_ret"]
    expected = run_backtest(
        direct,
        signal_col="threshold_grid_signal_0",
        returns_col="close_ret",
        returns_type="simple",
        max_leverage=1.0,
        dd_guard=False,
        periods_per_year=17_520,
        min_holding_bars=3,
    ).summary
    without_holding = run_backtest(
        direct,
        signal_col="threshold_grid_signal_0",
        returns_col="close_ret",
        returns_type="simple",
        max_leverage=1.0,
        dd_guard=False,
        periods_per_year=17_520,
        min_holding_bars=0,
    ).summary

    assert row["cumulative_return"] == pytest.approx(expected["cumulative_return"])
    assert row["total_turnover"] == pytest.approx(expected["total_turnover"])
    assert row["cumulative_return"] != pytest.approx(without_holding["cumulative_return"])
