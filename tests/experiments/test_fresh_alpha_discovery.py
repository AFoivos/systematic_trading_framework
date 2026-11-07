from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_series_equal

from src.experiments.support.fresh_alpha_discovery import (
    BarrierSpec,
    ExecutionSpec,
    RiskSpec,
    add_causal_research_features,
    build_fresh_signal,
    load_fresh_strategy_config,
    quote_aware_barrier_backtest,
    verified_raw_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRESH_CONFIG_ROOT = PROJECT_ROOT / "config" / "experiments" / "fresh_alpha_discovery"


def _synthetic_quotes(periods: int = 720) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=periods, freq="30min")
    time = np.arange(periods, dtype=float)
    mid_close = 100.0 + 0.025 * time + 0.8 * np.sin(time / 9.0)
    mid_open = np.r_[mid_close[0], mid_close[:-1]]
    half_spread = 0.02
    frame = pd.DataFrame(index=index)
    for side, sign in (("bid", -1.0), ("ask", 1.0)):
        open_ = mid_open + sign * half_spread
        close = mid_close + sign * half_spread
        frame[f"{side}_open"] = open_
        frame[f"{side}_close"] = close
        frame[f"{side}_high"] = np.maximum(open_, close) + 0.18
        frame[f"{side}_low"] = np.minimum(open_, close) - 0.18
    frame["open"] = (frame["bid_open"] + frame["ask_open"]) / 2.0
    frame["close"] = (frame["bid_close"] + frame["ask_close"]) / 2.0
    frame["high"] = (frame["bid_high"] + frame["ask_high"]) / 2.0
    frame["low"] = (frame["bid_low"] + frame["ask_low"]) / 2.0
    frame["volume"] = 1.0
    return frame


def test_fresh_yaml_configs_validate_against_the_isolated_contract() -> None:
    paths = sorted(FRESH_CONFIG_ROOT.glob("*/*.yaml"))
    assert len(paths) >= 5
    loaded = [load_fresh_strategy_config(path) for path in paths]
    assert {config.asset for config in loaded} == {"EURUSD", "USOIL", "ETHUSD"}
    assert all(config.execution.entry_delay_bars == 1 for config in loaded)
    assert all(config.research.validation_folds == 10 for config in loaded)


def test_fresh_signal_is_causal_when_future_quotes_and_ohlc_change() -> None:
    config = load_fresh_strategy_config(
        FRESH_CONFIG_ROOT / "eurusd" / "eurusd_session_structural_pullback.yaml"
    )
    source = _synthetic_quotes()
    baseline_frame = add_causal_research_features(source)
    baseline = build_fresh_signal(baseline_frame, config)

    changed = source.copy(deep=True)
    cutoff = 520
    future_index = changed.index[cutoff + 1 :]
    for column in changed.columns:
        if pd.api.types.is_numeric_dtype(changed[column]):
            changed.loc[future_index, column] = changed.loc[future_index, column] * 1.3 + 5.0
    changed_frame = add_causal_research_features(changed)
    changed_signal = build_fresh_signal(changed_frame, config)

    assert_series_equal(
        baseline.iloc[: cutoff + 1],
        changed_signal.iloc[: cutoff + 1],
        check_names=False,
    )


def test_quote_backtest_uses_next_bar_ask_entry_and_bid_exit() -> None:
    frame = _synthetic_quotes(periods=6)
    frame["research_atr_pct_24"] = 0.005
    signal = pd.Series([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=frame.index)
    result = quote_aware_barrier_backtest(
        frame,
        signal,
        risk=RiskSpec(risk_per_trade=0.01, max_leverage=1.0),
        execution=ExecutionSpec(
            entry_delay_bars=1,
            max_contiguous_minutes=45,
            extra_slippage_bps_per_side=0.0,
            conservative_cost_multiplier=2.0,
        ),
        barrier=BarrierSpec(
            take_profit_atr=100.0,
            stop_loss_atr=100.0,
            max_holding_bars=2,
            periods_per_year=17_520,
        ),
    )
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["entry_timestamp"] == frame.index[1]
    assert trade["exit_timestamp"] == frame.index[2]
    assert trade["entry_price"] == frame.loc[frame.index[1], "ask_open"]
    assert trade["exit_price"] == frame.loc[frame.index[2], "bid_close"]
    assert trade["exit_reason"] == "time_stop"


def test_ethusd_config_backtest_smoke_uses_raw_quotes() -> None:
    config = load_fresh_strategy_config(
        FRESH_CONFIG_ROOT / "ethusd" / "ethusd_donchian_breakout_long.yaml"
    )
    raw = verified_raw_frame(config).iloc[:2_000]
    frame = add_causal_research_features(raw)
    signal = build_fresh_signal(frame, config)
    result = quote_aware_barrier_backtest(
        frame,
        signal,
        risk=config.risk,
        execution=config.execution,
        barrier=replace(config.barrier, max_holding_bars=48),
    )
    assert result.returns.index.equals(frame.index)
    assert result.mark_to_market_equity.index.equals(frame.index)
    assert np.isfinite(result.mark_to_market_equity.to_numpy(dtype=float)).all()
