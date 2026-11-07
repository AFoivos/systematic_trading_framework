from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.manual_barrier import run_manual_barrier_backtest
from src.experiments.orchestration.feature_stage import apply_signal_step
from src.experiments.registry import SIGNAL_REGISTRY
from src.signals.ppo_adx_stochrsi_trend_signal import (
    build_ppo_adx_stochrsi_trend_signal,
    ppo_adx_stochrsi_trend_signal,
)
from src.utils.config import load_experiment_config


EXPECTED_SIGNAL_COLUMNS = {
    "signal",
    "position",
    "entry_long",
    "entry_short",
    "exit_long",
    "exit_short",
    "ppo_slope",
    "ema_trend_state",
    "directional_spread",
    "long_setup",
    "short_setup",
    "atr_stop_long",
    "atr_take_profit_long",
    "atr_stop_short",
    "atr_take_profit_short",
}


def _trend_frame() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01 00:00:00", periods=11, freq="15min", tz="UTC")
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0, 103.0, 102.0, 101.0, 100.0, 99.0, 98.0, 97.0, 98.0],
            "high": [100.5, 101.5, 102.5, 103.5, 102.5, 101.5, 100.5, 99.5, 98.5, 97.5, 98.5],
            "low": [99.5, 100.5, 101.5, 102.5, 101.5, 100.5, 99.5, 98.5, 97.5, 96.5, 97.5],
            "close": [100.0, 101.0, 102.0, 103.0, 102.0, 101.0, 100.0, 99.0, 98.0, 97.0, 98.0],
            "ema_50": [100.0, 101.0, 102.0, 103.0, 102.0, 99.0, 98.0, 99.5, 98.5, 97.5, 97.0],
            "ema_150": [100.0] * 11,
            "ppo": [-0.10, 0.10, 0.20, 0.30, 0.35, 0.10, -0.10, -0.20, -0.30, -0.35, -0.10],
            "ppo_signal": [-0.10, 0.05, 0.10, 0.20, 0.20, 0.10, -0.05, -0.10, -0.20, -0.15, -0.05],
            "adx": [25.0] * 11,
            "plus_di": [20.0, 30.0, 35.0, 40.0, 30.0, 20.0, 10.0, 10.0, 10.0, 15.0, 20.0],
            "minus_di": [10.0, 10.0, 12.0, 15.0, 20.0, 30.0, 35.0, 40.0, 45.0, 30.0, 20.0],
            "atr": [1.0] * 11,
            "stochrsi_k": [0.10, 0.13, 0.25, 0.40, 0.50, 0.60, 0.85, 0.75, 0.60, 0.50, 0.40],
            "stochrsi_d": [0.12, 0.14, 0.20, 0.35, 0.45, 0.55, 0.80, 0.80, 0.65, 0.55, 0.45],
        },
        index=idx,
    )


def test_ppo_adx_stochrsi_trend_signal_creates_state_and_is_registered() -> None:
    out, meta = build_ppo_adx_stochrsi_trend_signal(_trend_frame())

    assert meta["kind"] == "ppo_adx_stochrsi_trend"
    assert EXPECTED_SIGNAL_COLUMNS.issubset(out.columns)
    assert SIGNAL_REGISTRY["ppo_adx_stochrsi_trend"] is ppo_adx_stochrsi_trend_signal
    assert out["position"].tolist() == pytest.approx([0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, -1.0, -1.0, -1.0, 0.0])
    assert out["entry_long"].sum() == 1
    assert out["entry_short"].sum() == 1
    assert out["exit_long"].sum() == 1
    assert out["exit_short"].sum() == 1
    assert out["ema_trend_state"].tolist() == [0, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1]
    assert out.loc[out.index[2], "directional_spread"] == pytest.approx(23.0)


def test_ppo_adx_stochrsi_trend_signal_modes_gate_direction() -> None:
    long_only, _ = build_ppo_adx_stochrsi_trend_signal(_trend_frame(), {"mode": "long_only"})
    short_only, _ = build_ppo_adx_stochrsi_trend_signal(_trend_frame(), {"mode": "short_only"})

    assert long_only["position"].min() == 0.0
    assert long_only["entry_short"].sum() == 0
    assert short_only["position"].max() == 0.0
    assert short_only["entry_long"].sum() == 0


def test_ppo_adx_stochrsi_trend_signal_is_causal_under_future_mutations() -> None:
    frame = _trend_frame()
    baseline, _ = build_ppo_adx_stochrsi_trend_signal(frame)
    mutated = frame.copy()
    mutated.loc[mutated.index[6]:, ["close", "ppo", "ppo_signal", "plus_di", "minus_di"]] = [
        [200.0, 1.0, 1.0, 50.0, 5.0],
        [201.0, 1.0, 1.0, 50.0, 5.0],
        [202.0, 1.0, 1.0, 50.0, 5.0],
        [203.0, 1.0, 1.0, 50.0, 5.0],
        [204.0, 1.0, 1.0, 50.0, 5.0],
    ]

    changed, _ = build_ppo_adx_stochrsi_trend_signal(mutated)

    cutoff = frame.index[5]
    pd.testing.assert_frame_equal(
        baseline.loc[:cutoff, sorted(EXPECTED_SIGNAL_COLUMNS)],
        changed.loc[:cutoff, sorted(EXPECTED_SIGNAL_COLUMNS)],
    )


def test_apply_signal_step_supports_ppo_adx_stochrsi_trend() -> None:
    out = apply_signal_step(
        _trend_frame(),
        {
            "kind": "ppo_adx_stochrsi_trend",
            "params": {"signal_col": "trend_signal", "position_col": "trend_position"},
        },
    )

    assert "trend_signal" in out.columns
    assert "trend_position" in out.columns
    assert out["trend_signal"].abs().sum() > 0


def test_manual_barrier_volatility_stop_uses_signal_bar_volatility() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="15min")
    df = pd.DataFrame(
        {
            "open": [100.0, 100.0, 102.0, 102.0],
            "high": [100.5, 102.5, 102.5, 102.5],
            "low": [99.5, 99.5, 101.5, 101.5],
            "close": [100.0, 102.0, 102.0, 102.0],
            "signal": [1.0, 1.0, 0.0, 0.0],
            "atr_over_price": [0.01, 0.02, 0.02, 0.02],
        },
        index=idx,
    )

    result = run_manual_barrier_backtest(
        df,
        signal_col="signal",
        take_profit_r=2.0,
        stop_loss_r=1.0,
        risk_per_trade=0.005,
        max_holding_bars=3,
        stop_mode="volatility_stop",
        vol_col="atr_over_price",
    )

    trade = result.trades.iloc[0]
    assert trade["take_profit_price"] == pytest.approx(102.0)
    assert trade["stop_loss_price"] == pytest.approx(99.0)
    assert trade["position_size"] == pytest.approx(0.5)
    assert trade["exit_reason"] == "take_profit"
    assert trade["trade_r"] == pytest.approx(2.0)


def test_eurusd_m15_ppo_adx_stochrsi_trend_config_loads() -> None:
    cfg = load_experiment_config("config/experiments/eurusd_m15_ppo_adx_stochrsi_trend.yaml")

    assert cfg["data"]["source"] == "dukascopy_csv"
    assert cfg["data"]["symbol"] == "EURUSD"
    assert cfg["data"]["interval"] == "15m"
    assert cfg["signals"]["kind"] == "ppo_adx_stochrsi_trend"
    assert cfg["backtest"]["engine"] == "manual_barrier"
    assert cfg["backtest"]["stop_mode"] == "volatility_stop"
    assert cfg["backtest"]["vol_col"] == "atr_over_price"
    assert cfg["backtest"]["allow_short"] is True
