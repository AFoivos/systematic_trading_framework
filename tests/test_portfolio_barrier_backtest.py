from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.portfolio_barrier import run_portfolio_barrier_backtest
from src.experiments.optuna_search import load_optuna_spec_yaml, load_search_space_yaml, prepare_trial_config
from src.experiments.orchestration.backtest_stage import run_portfolio_backtest
from src.portfolio import PortfolioConstraints, PortfolioPerformance
from src.targets import build_directional_triple_barrier_target
from src.utils.config import load_experiment_config


_BARRIER_CFG = {
    "kind": "directional_triple_barrier",
    "direction_col": "direction",
    "candidate_col": "signal_candidate",
    "volatility_col": "atr_14",
    "entry_price_mode": "next_open",
    "profit_barrier_r": 1.4,
    "stop_barrier_r": 1.0,
    "vertical_barrier_bars": 4,
    "neutral_label": "stop",
    "tie_break": "closest_to_open",
    "add_r_multiple": True,
}


def _base_frame(*, side: float = 1.0, periods: int = 8) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=periods, freq="30min", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [100.0] * periods,
            "high": [100.3] * periods,
            "low": [99.7] * periods,
            "close": [100.0] * periods,
            "atr_14": [1.0] * periods,
            "signal": [0.0] * periods,
            "direction": [0.0] * periods,
            "signal_candidate": [0.0] * periods,
            "pred_is_oos": [True] * periods,
            "close_ret": [0.0] * periods,
        },
        index=idx,
    )
    frame.iloc[0, frame.columns.get_loc("signal")] = side
    frame.iloc[0, frame.columns.get_loc("direction")] = side
    frame.iloc[0, frame.columns.get_loc("signal_candidate")] = 1.0
    return frame


def _scenario_frame(name: str) -> pd.DataFrame:
    side = -1.0 if name.startswith("short") else 1.0
    frame = _base_frame(side=side)
    if name == "long_tp":
        frame.loc[frame.index[1], "high"] = 101.5
    elif name == "long_sl":
        frame.loc[frame.index[1], "low"] = 98.8
    elif name == "short_tp":
        frame.loc[frame.index[1], "low"] = 98.5
    elif name == "short_sl":
        frame.loc[frame.index[1], "high"] = 101.2
    elif name == "vertical":
        frame.loc[frame.index[4], "close"] = 100.2
    elif name == "same_bar":
        frame.loc[frame.index[1], "high"] = 101.5
        frame.loc[frame.index[1], "low"] = 98.8
    else:
        raise ValueError(name)
    return frame


def _run_barrier(frame: pd.DataFrame, **overrides):
    params = {
        "signal_col": "signal",
        "open_col": "open",
        "high_col": "high",
        "low_col": "low",
        "close_col": "close",
        "volatility_col": "atr_14",
        "entry_price_mode": "next_open",
        "profit_barrier_r": 1.4,
        "stop_barrier_r": 1.0,
        "vertical_barrier_bars": 4,
        "tie_break": "closest_to_open",
        "subset": "full",
        "alignment": "inner",
        "constraints": PortfolioConstraints(enforce_target_net_exposure=False),
        "gross_target": 1.0,
        "cost_per_turnover": 0.0,
        "slippage_per_turnover": 0.0,
        "periods_per_year": 12096,
    }
    params.update(overrides)
    return run_portfolio_barrier_backtest({"AAA": frame}, **params)


def _target(frame: pd.DataFrame) -> pd.DataFrame:
    out, _, _, _ = build_directional_triple_barrier_target(frame, dict(_BARRIER_CFG))
    return out


@pytest.mark.parametrize(
    ("scenario", "expected_label", "expected_hit_type", "expected_exit_reason", "r_positive"),
    [
        ("long_tp", 1.0, "profit", "take_profit", True),
        ("long_sl", 0.0, "stop", "stop_loss", False),
        ("short_tp", 1.0, "profit", "take_profit", True),
        ("short_sl", 0.0, "stop", "stop_loss", False),
        ("vertical", 0.0, "neutral", "vertical", True),
    ],
)
def test_portfolio_barrier_matches_directional_target_outcomes(
    scenario: str,
    expected_label: float,
    expected_hit_type: str,
    expected_exit_reason: str,
    r_positive: bool,
) -> None:
    frame = _scenario_frame(scenario)
    target = _target(frame)
    performance, _, _, meta = _run_barrier(frame)

    trade = performance.trades.iloc[0]
    assert target.loc[frame.index[0], "label"] == pytest.approx(expected_label)
    assert target.loc[frame.index[0], "label_hit_type"] == expected_hit_type
    assert trade["exit_reason"] == expected_exit_reason
    assert meta["trade_count"] == 1
    if r_positive:
        assert trade["realized_r"] > 0.0
    else:
        assert trade["realized_r"] < 0.0


def test_portfolio_barrier_same_bar_ambiguity_uses_target_tie_break() -> None:
    frame = _scenario_frame("same_bar")
    target = _target(frame)
    performance, _, _, _ = _run_barrier(frame)

    assert target.loc[frame.index[0], "label_hit_type"] == "stop"
    assert performance.trades.iloc[0]["exit_reason"] == "stop_loss"
    assert performance.trades.iloc[0]["realized_r"] < 0.0


def test_portfolio_barrier_no_trade_when_signal_is_zero() -> None:
    frame = _base_frame()
    frame["signal"] = 0.0
    frame["direction"] = 0.0
    frame["signal_candidate"] = 0.0

    performance, weights, diagnostics, meta = _run_barrier(frame)

    assert performance.trades.empty
    assert weights.abs().sum().sum() == pytest.approx(0.0)
    assert diagnostics["open_trade_count"].sum() == pytest.approx(0.0)
    assert meta["trade_count"] == 0


def test_portfolio_barrier_ignores_new_signal_while_asset_trade_is_open() -> None:
    frame = _scenario_frame("vertical")
    frame.loc[frame.index[1], "signal"] = 1.0

    performance, _, _, meta = _run_barrier(frame)

    assert len(performance.trades) == 1
    assert meta["ignored_open_signals"] == 1


def test_portfolio_barrier_multi_asset_independent_exits() -> None:
    aaa = _scenario_frame("long_tp")
    bbb = _scenario_frame("short_tp")
    performance, weights, diagnostics, meta = run_portfolio_barrier_backtest(
        {"AAA": aaa, "BBB": bbb},
        signal_col="signal",
        volatility_col="atr_14",
        constraints=PortfolioConstraints(
            min_weight=-1.0,
            max_weight=1.0,
            max_gross_leverage=2.0,
            enforce_target_net_exposure=False,
        ),
        gross_target=2.0,
        periods_per_year=12096,
    )

    assert set(performance.trades["asset"]) == {"AAA", "BBB"}
    assert set(performance.trades["exit_reason"]) == {"take_profit"}
    assert float(weights.abs().sum(axis=1).max()) <= 2.0 + 1e-12
    assert diagnostics["open_trade_count"].max() == pytest.approx(2.0)
    assert meta["trade_count"] == 2


def test_portfolio_barrier_remaps_asset_specific_event_times_to_inner_index() -> None:
    aaa = _scenario_frame("long_tp")
    bbb = _base_frame()
    bbb["signal"] = 0.0
    bbb = bbb.drop(index=bbb.index[1])

    performance, weights, _, meta = run_portfolio_barrier_backtest(
        {"AAA": aaa, "BBB": bbb},
        signal_col="signal",
        volatility_col="atr_14",
        alignment="inner",
        constraints=PortfolioConstraints(enforce_target_net_exposure=False),
        gross_target=1.0,
        periods_per_year=12096,
    )

    trade = performance.trades.iloc[0]
    assert trade["raw_entry_time"] == aaa.index[1]
    assert trade["raw_exit_time"] == aaa.index[1]
    assert trade["entry_time"] == aaa.index[2]
    assert trade["exit_time"] == aaa.index[2]
    assert bool(trade["entry_time_remapped"]) is True
    assert bool(trade["exit_time_remapped"]) is True
    assert meta["remapped_entry_timestamps"] == 1
    assert meta["remapped_exit_timestamps"] == 1
    assert meta["skipped_unalignable_timestamp"] == 0
    assert weights.index.equals(aaa.index.delete(1))


def test_portfolio_barrier_strict_remap_policy_skips_asset_specific_event_times() -> None:
    aaa = _scenario_frame("long_tp")
    bbb = _base_frame()
    bbb["signal"] = 0.0
    bbb = bbb.drop(index=bbb.index[1])

    performance, weights, diagnostics, meta = run_portfolio_barrier_backtest(
        {"AAA": aaa, "BBB": bbb},
        signal_col="signal",
        volatility_col="atr_14",
        alignment="inner",
        constraints=PortfolioConstraints(enforce_target_net_exposure=False),
        gross_target=1.0,
        periods_per_year=12096,
        event_time_remap_policy="skip",
    )

    assert performance.trades.empty
    assert weights.abs().sum().sum() == pytest.approx(0.0)
    assert diagnostics["open_trade_count"].sum() == pytest.approx(0.0)
    assert meta["event_time_remap_policy"] == "skip"
    assert meta["trade_count"] == 0
    assert meta["remapped_entry_timestamps"] == 0
    assert meta["remapped_exit_timestamps"] == 0
    assert meta["skipped_remapped_event_timestamps"] == 1
    assert meta["skipped_remapped_entry_timestamps"] == 1
    assert meta["skipped_remapped_exit_timestamps"] == 1


def test_portfolio_barrier_invalid_remap_policy_raises() -> None:
    with pytest.raises(ValueError, match="event_time_remap_policy"):
        _run_barrier(_scenario_frame("long_tp"), event_time_remap_policy="bad")


def test_portfolio_barrier_missing_atr_column_raises_clear_error() -> None:
    with pytest.raises(KeyError, match="atr_14"):
        _run_barrier(_scenario_frame("long_tp").drop(columns=["atr_14"]))


def test_portfolio_barrier_invalid_atr_raises_clear_error() -> None:
    frame = _scenario_frame("long_tp")
    frame.loc[frame.index[0], "atr_14"] = 0.0

    with pytest.raises(ValueError, match="invalid atr_14"):
        _run_barrier(frame)


def test_portfolio_barrier_missing_ohlc_column_raises_clear_error() -> None:
    with pytest.raises(KeyError, match="high"):
        _run_barrier(_scenario_frame("long_tp").drop(columns=["high"]))


def test_portfolio_vectorized_mode_remains_unchanged() -> None:
    idx = pd.date_range("2024-01-01", periods=4, freq="30min", tz="UTC")
    asset_frames = {
        "AAA": pd.DataFrame({"close_ret": [0.0, 0.01, 0.0, 0.0], "signal": [1.0, 1.0, 0.0, 0.0]}, index=idx),
        "BBB": pd.DataFrame({"close_ret": [0.0, -0.01, 0.0, 0.0], "signal": [-1.0, -1.0, 0.0, 0.0]}, index=idx),
    }
    cfg = {
        "data": {"alignment": "inner"},
        "backtest": {"engine": "vectorized", "returns_col": "close_ret", "signal_col": "signal", "returns_type": "simple"},
        "risk": {"cost_per_turnover": 0.0, "slippage_per_turnover": 0.0},
        "portfolio": {
            "enabled": True,
            "construction": "signal_weights",
            "long_short": True,
            "gross_target": 1.0,
            "constraints": {"min_weight": -1.0, "max_weight": 1.0, "max_gross_leverage": 1.0},
        },
    }

    performance, weights, _, meta = run_portfolio_backtest(asset_frames, cfg=cfg)

    assert meta["construction"] == "signal_weights"
    assert getattr(performance, "trades", None) is None
    assert not weights.empty


def test_portfolio_barrier_mode_returns_compatible_performance_object() -> None:
    cfg = {
        "data": {"alignment": "inner"},
        "backtest": {
            "engine": "portfolio_barrier",
            "returns_col": "close_ret",
            "signal_col": "signal",
            "returns_type": "simple",
            "volatility_col": "atr_14",
            "profit_barrier_r": 1.4,
            "stop_barrier_r": 1.0,
            "vertical_barrier_bars": 4,
            "entry_price_mode": "next_open",
            "tie_break": "closest_to_open",
        },
        "risk": {"cost_per_turnover": 0.0, "slippage_per_turnover": 0.0, "target_vol": None, "sizing": {}},
        "portfolio": {
            "enabled": True,
            "construction": "signal_weights",
            "gross_target": 1.0,
            "constraints": {"min_weight": -1.0, "max_weight": 1.0, "max_gross_leverage": 1.0},
        },
    }

    performance, weights, diagnostics, meta = run_portfolio_backtest({"AAA": _scenario_frame("long_tp")}, cfg=cfg)

    assert isinstance(performance, PortfolioPerformance)
    assert isinstance(performance.trades, pd.DataFrame)
    assert len(performance.trades) == 1
    assert "take_profit" in set(performance.trades["exit_reason"])
    assert not weights.empty
    assert not diagnostics.empty
    assert meta["construction"] == "portfolio_barrier"


def test_portfolio_barrier_mode_supports_ftmo_risk_per_trade_sizing() -> None:
    frame = _scenario_frame("long_tp")
    frame["atr_pct"] = 0.01
    frame["pred_prob"] = 1.0

    cfg = {
        "data": {"alignment": "inner"},
        "backtest": {
            "engine": "portfolio_barrier",
            "returns_col": "close_ret",
            "signal_col": "signal",
            "returns_type": "simple",
            "volatility_col": "atr_14",
            "profit_barrier_r": 1.4,
            "stop_barrier_r": 1.0,
            "vertical_barrier_bars": 4,
            "entry_price_mode": "next_open",
            "tie_break": "closest_to_open",
            "min_holding_bars": 0,
        },
        "risk": {
            "cost_per_turnover": 0.0,
            "slippage_per_turnover": 0.0,
            "target_vol": None,
            "sizing": {
                "kind": "ftmo_risk_per_trade",
                "output_col": "signal_ftmo_sized",
                "vol_col": "atr_pct",
                "confidence_col": "pred_prob",
                "confidence_mode": "meta_success",
                "risk_per_trade": 0.0025,
                "stop_mult": 1.0,
                "max_leverage": 0.25,
                "min_leverage": 0.0,
                "min_abs_signal": 0.5,
            },
        },
        "portfolio": {
            "enabled": True,
            "construction": "signal_weights",
            "gross_target": 1.0,
            "constraints": {"min_weight": -1.0, "max_weight": 1.0, "max_gross_leverage": 1.0},
        },
    }

    performance, weights, _, meta = run_portfolio_backtest({"AAA": frame}, cfg=cfg)

    trade = performance.trades.iloc[0]
    assert trade["signal"] == pytest.approx(0.25)
    assert trade["position_weight"] == pytest.approx(0.25)
    assert float(weights["AAA"].max()) == pytest.approx(0.25)
    assert meta["construction"] == "portfolio_barrier"
    assert meta["sizing"]["kind"] == "ftmo_risk_per_trade"


def test_portfolio_barrier_costs_and_slippage_reduce_trade_return() -> None:
    no_cost, _, _, _ = _run_barrier(_scenario_frame("long_tp"))
    with_cost, _, _, _ = _run_barrier(
        _scenario_frame("long_tp"),
        cost_per_turnover=0.001,
        slippage_per_turnover=0.001,
    )

    no_cost_trade = no_cost.trades.iloc[0]
    cost_trade = with_cost.trades.iloc[0]
    assert cost_trade["cost"] > 0.0
    assert cost_trade["slippage"] > 0.0
    assert cost_trade["net_return"] < no_cost_trade["net_return"]
    assert cost_trade["realized_r"] < no_cost_trade["realized_r"]


def test_indicator_model_adaptive_pullback_barrier_yaml_validates() -> None:
    cfg = load_experiment_config("config/experiments/indicator_model_adaptive_pullback_barrier.yaml")

    assert cfg["backtest"]["engine"] == "portfolio_barrier"
    assert cfg["backtest"]["profit_barrier_r"] == pytest.approx(cfg["model"]["target"]["profit_barrier_r"])
    assert cfg["backtest"]["stop_barrier_r"] == pytest.approx(cfg["signals"]["params"]["stop_barrier_r"])
    assert cfg["portfolio"]["enabled"] is True


def test_barrier_optuna_updates_target_signal_and_backtest_paths() -> None:
    cfg = load_experiment_config("config/experiments/indicator_model_adaptive_pullback_barrier.yaml")
    optuna_path = "config/optuna/indicator_model_adaptive_pullback_barrier_optuna.yaml"
    search_space = load_search_space_yaml(optuna_path)
    optuna_spec = load_optuna_spec_yaml(optuna_path)

    trial_cfg = prepare_trial_config(
        cfg,
        trial_params={"profit_barrier_r": 1.6, "stop_barrier_r": 0.9, "vertical_barrier_bars": 5},
        search_space=search_space,
    )

    assert trial_cfg["model"]["target"]["profit_barrier_r"] == pytest.approx(1.6)
    assert trial_cfg["signals"]["params"]["profit_barrier_r"] == pytest.approx(1.6)
    assert trial_cfg["backtest"]["profit_barrier_r"] == pytest.approx(1.6)
    assert trial_cfg["model"]["target"]["stop_barrier_r"] == pytest.approx(0.9)
    assert trial_cfg["signals"]["params"]["stop_barrier_r"] == pytest.approx(0.9)
    assert trial_cfg["backtest"]["stop_barrier_r"] == pytest.approx(0.9)
    assert trial_cfg["model"]["target"]["vertical_barrier_bars"] == 5
    assert trial_cfg["backtest"]["vertical_barrier_bars"] == 5
    constraint_paths = {item.metric_path for item in optuna_spec["objective"].constraints}
    assert "evaluation.primary_summary.cost_to_gross_pnl" in constraint_paths
    assert "evaluation.primary_summary.gross_pnl" in constraint_paths
